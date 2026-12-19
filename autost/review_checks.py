"""Scores by gap to the next perimeter, and a distance-only baseline.

    python -m autost.review_checks [--folds 1,2]

Two checks on the trained models; nothing is retrained.

1. Gap to the next perimeter. The target is the next OBSERVED perimeter, which
   is not always the next day. Each fold's model is scored on its own test
   fires, at the threshold chosen on its validation fold, separately for crops
   whose next perimeter is 1 day, 2 days, or 3 or more days after day t.

2. A distance-only rule: "an unburned cell burns if it lies within d cells of
   day t's fire" (Euclidean distance inside the crop, 30 m cells). d (1-60
   cells) is chosen on each fold's validation fires (best spread-region F1) and
   scored on the test fires, on the same cells as the model. Two versions: one
   d for all crops ("one_d"), and one d per gap class ("d_per_gap"), since the
   model is also told the days to the next perimeter. Its AUC ranks cells by
   distance alone.

Both are reported for the spread region (cells unburned on day t) and the
front band (unburned cells next to day t's fire).

Writes to <data_root>/evaluation/:
    gap_per_fold.csv        model: fold x gap class (1, 2, 3+, all) x region
    distance_baseline.csv   distance rule: fold x gap class x region x version
    gap_summary.csv         mean and sd over folds of both, with the number of
                            folds in which the model beat the distance rule
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt
from torch.utils.data import DataLoader

from . import config as C
from . import folds as FO
from .data import Crops, manifest
from .evaluate import load_model
from .metrics import Counter, front_band, scores_from_counts

GAPS = ["1", "2", "3+"]
REGIONS = ["spread", "front_band"]
NB = 200          # distance bins, one cell each; the last holds 199+ cells and crops with no fire
D_MAX = 60        # largest d tried


def gap_class(days: int) -> str:
    return "1" if days <= 1 else "2" if days == 2 else "3+"


def crop_gaps(ds) -> list[str]:
    d = pd.to_datetime(ds.rows["date"])
    n = pd.to_datetime(ds.rows["next_date"])
    return [gap_class(int(x)) for x in (n - d).dt.days]


def distance_bins(fire: np.ndarray) -> np.ndarray:
    """(B,H,W) bool -> distance to the nearest fire cell, in whole cells (capped at NB-1)."""
    out = np.full(fire.shape, NB - 1, dtype=np.int64)
    for i, f in enumerate(fire):
        if f.any():
            out[i] = np.minimum(np.floor(distance_transform_edt(~f)), NB - 1).astype(np.int64)
    return out


class DistanceCounter:
    """Burned / unburned cell counts by distance to day t's fire."""

    def __init__(self):
        self.pos = np.zeros(NB, np.int64)
        self.neg = np.zeros(NB, np.int64)

    def add(self, bins, target, mask):
        b, t = bins[mask], target[mask] > 0.5
        self.pos += np.bincount(b[t], minlength=NB)
        self.neg += np.bincount(b[~t], minlength=NB)

    def counts(self, d):
        """(tp, fp, fn, tn) for the rule 'burns if within d cells'."""
        return (int(self.pos[:d + 1].sum()), int(self.neg[:d + 1].sum()),
                int(self.pos[d + 1:].sum()), int(self.neg[d + 1:].sum()))

    def scores(self, d):
        return scores_from_counts(*self.counts(d))

    def best_d(self):
        return max(range(1, D_MAX + 1), key=lambda d: self.scores(d)["f1"])

    def auc(self):
        """AUC of ranking cells by closeness (ties counted half)."""
        P, N = int(self.pos.sum()), int(self.neg.sum())
        if P == 0 or N == 0:
            return float("nan")
        farther = N - np.cumsum(self.neg)            # negatives in later (farther) bins
        return float((self.pos * (farther + 0.5 * self.neg)).sum() / (P * N))


def _batches(ds, batch_size):
    """(static, daily, target, gap list) per batch, in dataset order."""
    gaps = crop_gaps(ds)
    i0 = 0
    for (xs, xd), y in DataLoader(ds, batch_size=batch_size, shuffle=False):
        yield xs, xd, y.numpy()[:, 0], gaps[i0:i0 + len(y)]
        i0 += len(y)


def choose_d(ds, batch_size):
    """d for all crops and d per gap class, best spread-region F1 on these (validation) crops."""
    h = {g: DistanceCounter() for g in GAPS + ["all"]}
    for _, xd, t, gaps in _batches(ds, batch_size):
        fire = xd[:, -1, 0].numpy() > 0
        b = distance_bins(fire)
        for j, g in enumerate(gaps):
            for key in (g, "all"):
                h[key].add(b[j], t[j], ~fire[j])
    return h["all"].best_d(), {g: h[g].best_d() for g in GAPS}


def score_fold(model, ds, device, band_k, batch_size):
    """Model Counters and distance counters by (gap, region), and crop counts by gap."""
    keys = [(g, r) for g in GAPS + ["all"] for r in REGIONS]
    mc = {k: Counter() for k in keys}
    dc = {k: DistanceCounter() for k in keys}
    ncrop = {g: 0 for g in GAPS + ["all"]}
    with torch.no_grad():
        for xs, xd, t, gaps in _batches(ds, batch_size):
            p = torch.sigmoid(model(xs.to(device), xd.to(device)).float()).cpu().numpy()[:, 0]
            fire = xd[:, -1, 0].numpy() > 0
            band = front_band(fire, band_k)
            b = distance_bins(fire)
            for j, g in enumerate(gaps):
                for key in (g, "all"):
                    ncrop[key] += 1
                    for r, m in (("spread", ~fire[j]), ("front_band", band[j])):
                        mc[(key, r)].add(p[j], t[j], m)
                        dc[(key, r)].add(b[j], t[j], m)
    return mc, dc, ncrop


def summarise(pf: pd.DataFrame, bf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in REGIONS:
        for g in GAPS + ["all"]:
            a = pf[(pf.region == r) & (pf.gap == g)].set_index("fold")
            rows.append({"region": r, "gap": g, "method": "model", "crops": int(a.crops.sum()),
                         "folds": len(a), "f1_mean": a.f1.mean(), "f1_sd": a.f1.std(),
                         "auc_mean": a.auc.mean(), "precision_mean": a.precision.mean(),
                         "recall_mean": a.recall.mean(), "model_better_folds": ""})
            for v in ("one_d", "d_per_gap"):
                c = bf[(bf.region == r) & (bf.gap == g) & (bf.version == v)].set_index("fold")
                rows.append({"region": r, "gap": g, "method": f"distance_{v}", "crops": int(a.crops.sum()),
                             "folds": len(c), "f1_mean": c.f1.mean(), "f1_sd": c.f1.std(),
                             "auc_mean": c.auc.mean(), "precision_mean": c.precision.mean(),
                             "recall_mean": c.recall.mean(),
                             "model_better_folds": int((a.f1 > c.f1.loc[a.index]).sum())})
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

    rows, brows = [], []
    for k in folds:
        path = models / f"{cfg.model['training']['name']}_fold{k}.pt"
        if not path.exists():
            print(f"fold {k}: no model ({path}) -- skipped")
            continue
        _, val_f, test_f = FO.roles(table, k, n)
        d_all, d_gap = choose_d(Crops(cfg, val_f, man), a.batch_size)
        model, ck = load_model(path, device)
        thr = float(ck["threshold"])
        ds = Crops(cfg, test_f, man)
        mc, dc, ncrop = score_fold(model, ds, device, int(ev["band_k"]), a.batch_size)
        for g in GAPS + ["all"]:
            for r in REGIONS:
                rows.append({"fold": k, "gap": g, "region": r, "crops": ncrop[g], "threshold": thr,
                             **mc[(g, r)].scores(thr), "auc": mc[(g, r)].auc()})
                h = dc[(g, r)]
                brows.append({"fold": k, "gap": g, "region": r, "version": "one_d", "d_cells": str(d_all),
                              **h.scores(d_all), "auc": h.auc()})
                if g != "all":
                    brows.append({"fold": k, "gap": g, "region": r, "version": "d_per_gap",
                                  "d_cells": str(d_gap[g]), **h.scores(d_gap[g]), "auc": h.auc()})
        for r in REGIONS:        # d_per_gap over all crops: add up the per-gap confusion counts
            tot = np.sum([dc[(g, r)].counts(d_gap[g]) for g in GAPS], axis=0)
            brows.append({"fold": k, "gap": "all", "region": r, "version": "d_per_gap",
                          "d_cells": "/".join(str(d_gap[g]) for g in GAPS),
                          **scores_from_counts(*tot), "auc": dc[("all", r)].auc()})
        f1 = {g: mc[(g, "spread")].scores(thr)["f1"] for g in GAPS + ["all"]}
        print(f"fold {k}: {len(ds)} crops, threshold {thr:.2f}, model spread F1 "
              + ", ".join(f"{g} day {v:.3f}" for g, v in f1.items())
              + f" | distance rule d={d_all} F1 {dc[('all', 'spread')].scores(d_all)['f1']:.3f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not rows:
        print("no folds evaluated")
        return
    pf, bf = pd.DataFrame(rows), pd.DataFrame(brows)
    pf.to_csv(out / "gap_per_fold.csv", index=False)
    bf.to_csv(out / "distance_baseline.csv", index=False)
    summ = summarise(pf, bf)
    summ.to_csv(out / "gap_summary.csv", index=False)
    for r in summ[summ.region == "spread"].itertuples():
        extra = f"  (model better in {r.model_better_folds}/{r.folds} folds)" if r.method != "model" else ""
        print(f"gap {r.gap:3s} {r.method:20s} F1 {r.f1_mean:.3f} ± {r.f1_sd:.3f}  AUC {r.auc_mean:.3f}{extra}")
    print(f"-> {out / 'gap_per_fold.csv'}, {out / 'distance_baseline.csv'}, {out / 'gap_summary.csv'}")


if __name__ == "__main__":
    main()
