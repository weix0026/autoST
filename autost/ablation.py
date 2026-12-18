"""Grouped ablation of the management-related inputs.

    python -m autost.ablation [--folds 1,2]

Each fold's model is scored on its own test fires, at the threshold chosen on
its validation fold, three times: with the inputs as they are, and with a
group of static channels set to 0. Every input is scaled to 0-1, and 0 means
"absent" for all of these channels (no line, no POD boundary, no recent burn,
no treatment, no road). The models are not retrained: the test measures how
the trained models depend on this information, not the causal effect of
firelines or treatments.

Scenarios:
    original                inputs as published
    zero_management         Hand Line, Dozer Line, Other Line, PODs, Recent Burn,
                            Fuel Treatment set to 0; roads kept (many firelines run
                            along roads, but a road alone is not a management feature)
    zero_management_roads   the same six channels and Roads set to 0

Writes to <data_root>/evaluation/:
    ablation_per_fold.csv   every fold x scenario x region (spread, front_band)
    ablation_summary.csv    mean and sd over folds, the change from original,
                            and the number of folds in which the metric fell
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import config as C
from . import folds as FO
from .data import Crops, manifest
from .evaluate import load_model
from .metrics import Counter, front_band

MANAGEMENT = ["Hand Line", "Dozer Line", "Other Line", "PODs", "Recent Burn", "Fuel Treatment"]
SCENARIOS = {
    "original": [],
    "zero_management": MANAGEMENT,
    "zero_management_roads": MANAGEMENT + ["Roads"],
}
METRICS = ["f1", "auc", "precision", "recall", "specificity", "npv", "area_ratio"]


def channel_index(static_names, names):
    missing = [n for n in names if n not in static_names]
    if missing:
        raise KeyError(f"channels not in the model's static inputs: {missing}")
    return [static_names.index(n) for n in names]


def score_fold(model, loader, device, band_k, zero_idx):
    """{(scenario, region): Counter} for one model over its test crops."""
    cnt = {(s, r): Counter() for s in zero_idx for r in ("spread", "front_band")}
    with torch.no_grad():
        for (xs, xd), y in loader:
            fire = xd[:, -1, 0].numpy() > 0
            t = y.numpy()[:, 0]
            band = front_band(fire, band_k)
            xd_dev = xd.to(device)
            for s, idx in zero_idx.items():
                xin = xs.clone()
                if idx:
                    xin[:, idx] = 0
                p = torch.sigmoid(model(xin.to(device), xd_dev).float()).cpu().numpy()[:, 0]
                cnt[(s, "spread")].add(p, t, ~fire)
                cnt[(s, "front_band")].add(p, t, band)
    return cnt


def summarise(pf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (region, s), g in pf.groupby(["region", "scenario"], sort=False):
        o = pf[(pf.region == region) & (pf.scenario == "original")].set_index("fold")
        g = g.set_index("fold")
        r = {"region": region, "scenario": s, "folds": len(g)}
        for m in METRICS:
            d = g[m] - o.loc[g.index, m]
            r.update({f"{m}_mean": g[m].mean(), f"{m}_sd": g[m].std(),
                      f"{m}_change": d.mean(), f"{m}_folds_lower": int((d < 0).sum())})
        pred, pred0 = g["pred_burn_cells"].sum(), o.loc[g.index, "pred_burn_cells"].sum()
        r["pred_burn_cells_change_pct"] = 100 * (pred / pred0 - 1)
        rows.append(r)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-config", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--folds", default="all")
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args(argv)
    cfg = C.load(a.data_config, a.config)
    ev = cfg.model["evaluation"]
    n = int(cfg.model["folds"]["n"])
    folds = range(1, n + 1) if a.folds == "all" else [int(x) for x in a.folds.split(",")]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    out = cfg.data_path(ev["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    models = cfg.data_path(cfg.model["training"]["out_dir"])
    man, table = manifest(cfg), FO.load(cfg)

    rows = []
    for k in folds:
        path = models / f"{cfg.model['training']['name']}_fold{k}.pt"
        if not path.exists():
            print(f"fold {k}: no model ({path}) -- skipped")
            continue
        model, ck = load_model(path, device)
        zero_idx = {s: channel_index(list(ck["static_names"]), names) for s, names in SCENARIOS.items()}
        _, _, test_f = FO.roles(table, k, n)
        ds = Crops(cfg, test_f, man)
        dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False)
        cnt = score_fold(model, dl, device, int(ev["band_k"]), zero_idx)
        thr = float(ck["threshold"])
        for (s, region), c in cnt.items():
            sc = c.scores(thr)
            pred, obs = sc["tp"] + sc["fp"], sc["tp"] + sc["fn"]
            rows.append({"fold": k, "scenario": s, "region": region, "threshold": thr, **sc,
                         "auc": c.auc(), "pred_burn_cells": pred, "obs_burn_cells": obs,
                         "area_ratio": pred / obs if obs else float("nan"), "test_crops": len(ds)})
        f1 = {s: cnt[(s, "spread")].scores(thr)["f1"] for s in SCENARIOS}
        print(f"fold {k}: {len(ds)} crops, threshold {thr:.2f}, spread F1 "
              + ", ".join(f"{s} {v:.4f}" for s, v in f1.items()), flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not rows:
        print("no folds evaluated")
        return
    pf = pd.DataFrame(rows)
    pf.to_csv(out / "ablation_per_fold.csv", index=False)
    summ = summarise(pf)
    summ.to_csv(out / "ablation_summary.csv", index=False)
    for r in summ[summ.region == "spread"].itertuples():
        print(f"{r.scenario:22s} F1 {r.f1_mean:.3f} ± {r.f1_sd:.3f}  AUC {r.auc_mean:.3f}  "
              f"predicted area {r.area_ratio_mean:.2f}x observed  "
              f"(F1 lower in {r.f1_folds_lower}/{r.folds} folds)")
    print(f"-> {out / 'ablation_per_fold.csv'}, {out / 'ablation_summary.csv'}")


if __name__ == "__main__":
    main()
