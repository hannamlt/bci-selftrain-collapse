"""
Run the self-training experiment on real multi-day recordings: FALCON M2
(monkey, 96-channel Utah arrays, 2D finger velocity, 20 ms bins).

Each recording day is one session. The decoder is calibrated with labels on the
first day only; on every later day it sees the first half of the data without
labels (and may self-train on it), and is evaluated on the second half.

1) Download the data (about 1 GB) with the DANDI CLI:
       pip install -r requirements-falcon.txt
       dandi download DANDI:000953
   This creates a folder 000953/ with the NWB files.

2) Run:
       python3 falcon_m2.py --data_dir 000953 --model ridge     # ~1 min
       python3 falcon_m2.py --data_dir 000953 --model gru       # ~10-30 min on CPU

   Check the pipeline without data:  python3 falcon_m2.py --selftest
"""
import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import selftrain_collapse as lin

BIN_SMOOTH = 5   # bins (100 ms) boxcar smoothing of sqrt spike counts


def find_sessions(data_dir):
    """Group NWB files by recording day, sorted chronologically."""
    from falcon_challenge.config import FalconConfig, FalconTask
    cfg = FalconConfig(task=FalconTask.m2)
    files = sorted(Path(data_dir).rglob("*.nwb"))
    if not files:
        sys.exit(f"No .nwb files found under {data_dir}. Did you run `dandi download DANDI:000953`?")
    by_day = defaultdict(list)
    for f in files:
        if "eval" in f.stem:          # evaluation splits hold no labels
            continue
        day = cfg.hash_dataset(f.stem).split("_")[-1]
        by_day[day].append(f)
    return [(day, by_day[day]) for day in sorted(by_day)]


def load_day(paths):
    from falcon_challenge.dataloaders import load_nwb
    from falcon_challenge.config import FalconTask
    xs, ys = [], []
    for p in paths:
        counts, vel, _, eval_mask = load_nwb(p, dataset=FalconTask.m2)
        x = preprocess(counts)
        m = eval_mask if eval_mask.sum() > 0.2 * len(eval_mask) else np.ones(len(x), bool)
        xs.append(x[m])
        ys.append(vel[m])
    return np.vstack(xs), np.vstack(ys)


def preprocess(counts):
    k = np.ones(BIN_SMOOTH) / BIN_SMOOTH
    return np.apply_along_axis(lambda c: np.convolve(c, k, "same"), 0,
                               np.sqrt(counts.astype(float)))


def standardize(days):
    """z-score features per day (as a deployed decoder would), and velocity
    with day-0 statistics (so all days share one label scale)."""
    mu_y, sd_y = days[0][1].mean(0), days[0][1].std(0)
    out = []
    for X, Y in days:
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        out.append((X, (Y - mu_y) / sd_y))
    return out


def selftest_days(rng):
    """Synthetic stand-in with the same shapes as FALCON M2, uneven day lengths."""
    units = lin.new_units(96, rng)
    days = []
    for d in range(6):
        if d:
            units = lin.drift(units, rng)
        n = int(rng.integers(1500, 4000))
        v = lin.velocity(n, rng)
        pd = np.stack([np.cos(units["theta"]), np.sin(units["theta"])], 1)
        counts = rng.poisson(np.exp(units["base"] + units["gain"] * (v @ pd.T)))
        days.append((preprocess(counts), v * 3.0 + 1.0))
    return [f"day{d}" for d in range(6)], days


def report_linear(sessions, rounds, seeds, out_dir, labels):
    rows = []
    for K in rounds:
        res = [lin.run(sd, K, sessions) for sd in seeds]
        rows.append((K, {k: np.mean([np.mean(r[0][k]) for r in res]) for k in lin.STRATS},
                     {k: np.mean([np.mean(r[1][k]) for r in res]) for k in lin.STRATS},
                     {k: np.mean([r[0][k] for r in res], 0) for k in lin.STRATS}))
    L = [f"FALCON M2, ridge decoder: mean R^2 over days {labels[1]}..{labels[-1]} "
         f"(calibrated on {labels[0]}, {len(seeds)} seeds)",
         f"frozen {rows[0][1]['frozen']:.3f} | oracle {rows[0][1]['oracle']:.3f}", "",
         "rounds/session | " + " | ".join(f"{K:>5}" for K, *_ in rows)]
    for k in ["replacement", "guard", "fixed_budget"]:
        L.append(f"{k:14s} | " + " | ".join(f"{r[k]:.3f}" for _, r, _, _ in rows))
    L += ["", "Output variance relative to frozen decoder"]
    for k in ["replacement", "guard", "fixed_budget"]:
        L.append(f"{k:14s} | " + " | ".join(f"{v[k]:.2f} " for _, _, v, _ in rows))
    L += ["", f"Per-day R^2 at {rows[-1][0]} rounds/session:",
          "day        | " + " | ".join(f"{k[:7]:>7}" for k in lin.STRATS)]
    for i, day in enumerate(labels[1:]):
        L.append(f"{day:10s} | " + " | ".join(f"{rows[-1][3][k][i]:7.3f}" for k in lin.STRATS))
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(out_dir, "results_falcon_ridge.txt"), "w").write(txt + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="000953")
    ap.add_argument("--model", choices=["ridge", "gru", "both"], default="ridge")
    ap.add_argument("--out", default="assets/falcon")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.selftest:
        labels, days = selftest_days(np.random.default_rng(0))
    else:
        found = find_sessions(a.data_dir)
        print(f"Found {len(found)} recording days: {[d for d, _ in found]}")
        labels = [d for d, _ in found]
        days = [load_day(paths) for _, paths in found]
    sessions = standardize(days)
    print("bins per day:", [len(X) for X, _ in sessions])
    assert sessions[0][0].shape[1] == 96, "expected 96 channels (FALCON M2)"

    if a.model in ("ridge", "both"):
        report_linear(sessions, [1, 5, 20, 50], [0, 1, 2], a.out, labels)
    if a.model in ("gru", "both"):
        import selftrain_rnn as rnn
        rounds = [1, 5] if a.selftest else rnn.ROUNDS
        seeds = [0] if a.selftest else rnn.SEEDS
        if a.selftest:
            rnn.CAL_EPOCHS = 5
        res = {K: [rnn.run(sd, K, sessions, cache_key="falcon") for sd in seeds] for K in rounds}
        rnn.SEEDS = seeds
        rnn.summarize(res, a.out, tag="FALCON M2, GRU decoder")
        for f in ("results_rnn.txt", "selftrain_rnn.png"):
            src = os.path.join(a.out, f)
            os.replace(src, os.path.join(a.out, f.replace("rnn", "falcon_gru")))


if __name__ == "__main__":
    main()
