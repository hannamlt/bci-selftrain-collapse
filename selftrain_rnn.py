"""
Self-training collapse with a nonlinear (GRU) decoder, on the same simulated
drifting data as selftrain_collapse.py.

Why a nonlinear decoder can collapse at all: fine-tuning a network on its own
outputs gives zero gradient by itself. Shrinkage comes from standard training
choices, here input-noise augmentation (common in BCI decoders) and weight
decay. With noisy inputs, the best fit to the model's own outputs is an
attenuated version of them (regression dilution), so each round shrinks the
output a little, and the shrinkage compounds.

Strategies (same as the linear script):
- frozen       : day-0 GRU, never updated
- oracle       : fine-tuned with true labels each session (upper bound)
- replacement  : fine-tuned only on its own pseudo-labels, K rounds per session
- fixed_budget : each round trains on half day-0 labeled windows, half
                 pseudo-labeled windows accumulated from past sessions
- guard        : replacement, but an update is rejected if its output variance
                 drops below 0.9x the frozen decoder's, or its correlation with
                 the frozen decoder's output drops below 0.9

Also reports direction-selective collapse: the decoder's gain along 8 movement
directions, to see whether collapse hits some directions before others.

Usage: python3 selftrain_rnn.py [output_dir]   (default: assets)
Runtime: about 5-10 minutes on a laptop CPU.
"""
import sys
import os
import copy
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from selftrain_collapse import new_units, drift, record, r2, corr, N_UNITS, N_SESSIONS, T

torch.set_num_threads(max(1, os.cpu_count() or 1))

ROUNDS = [1, 5, 20]
SEEDS = [0, 1, 2]
STRATS = ["frozen", "oracle", "replacement", "fixed_budget", "guard"]
WIN, STRIDE = 20, 5          # training windows (bins)
HID = 64
NOISE = 0.5                  # input-noise augmentation (std, z-scored features)
WD = 1e-3                    # weight decay
LR = 3e-3
CAL_EPOCHS = 40              # day-0 calibration and oracle fine-tuning
ST_EPOCHS = 3                # epochs per self-training round


class GRUDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(N_UNITS, HID, batch_first=True)
        self.out = nn.Linear(HID, 2)

    def forward(self, x):
        h, _ = self.gru(x)
        return self.out(h)


def windows(X, Y):
    idx = np.arange(0, len(X) - WIN + 1, STRIDE)
    xs = np.stack([X[i:i + WIN] for i in idx])
    ys = np.stack([Y[i:i + WIN] for i in idx])
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32)


def train(model, xw, yw, epochs, gen):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    model.train()
    n = len(xw)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for b in range(0, n, 64):
            i = perm[b:b + 64]
            x = xw[i] + NOISE * torch.randn(xw[i].shape, generator=gen)
            loss = ((model(x) - yw[i]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model, X):
    """Predict in the same regime the model is trained in: overlapping WIN-bin
    windows with a fresh hidden state, averaged where windows overlap.
    (Pseudo-labels from a different regime, e.g. one long continuous pass,
    make self-training diverge; see README.)"""
    model.eval()
    starts = list(range(0, len(X) - WIN + 1, STRIDE))
    if starts[-1] != len(X) - WIN:
        starts.append(len(X) - WIN)
    xw = torch.tensor(np.stack([X[i:i + WIN] for i in starts]), dtype=torch.float32)
    P = model(xw).numpy()
    out = np.zeros((len(X), 2))
    cnt = np.zeros(len(X))
    for j, i in enumerate(starts):
        out[i:i + WIN] += P[j]
        cnt[i:i + WIN] += 1
    return out / cnt[:, None]


@torch.no_grad()
def predict_continuous(model, X):
    """One long pass with the hidden state carried through (deployment-style)."""
    model.eval()
    return model(torch.tensor(X[None], dtype=torch.float32))[0].numpy()


def direction_gains(Y, P, nbins=8):
    """Gain of the decoded velocity along the true movement direction, per direction bin."""
    ang = np.arctan2(Y[:, 1], Y[:, 0])
    spd = np.linalg.norm(Y, axis=1)
    u = Y / (spd[:, None] + 1e-9)
    proj = (P * u).sum(1)                       # decoded speed along true direction
    bins = ((ang + np.pi) / (2 * np.pi) * nbins).astype(int) % nbins
    gains = []
    for b in range(nbins):
        m = (bins == b) & (spd > 0.5)
        gains.append((proj[m] @ spd[m]) / (spd[m] @ spd[m]))
    return np.array(gains)


_ORACLE = {}


def run(seed, K, sessions=None, cache_key="sim"):
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    if sessions is None:
        units = new_units(N_UNITS, rng)
        sessions = []
        for s in range(N_SESSIONS):
            if s > 0:
                units = drift(units, rng)
            sessions.append(record(units, T, rng))

    X0, Y0 = sessions[0]
    x0w, y0w = windows(X0, Y0)
    m0 = train(GRUDecoder(), x0w, y0w, CAL_EPOCHS, gen)
    M = {k: copy.deepcopy(m0) for k in STRATS}
    bank_x, bank_y = [], []
    out = {k: dict(r2=[], var=[], gains=[]) for k in STRATS}

    for s in range(1, len(sessions)):
        X, Y = sessions[s]
        h = len(X) // 2
        Xtr, Ytr, Xev, Yev = X[:h], Y[:h], X[h:], Y[h:]
        ref = predict(m0, Xtr)

        key = (seed, s, id(sessions) if cache_key is None else cache_key)
        if key not in _ORACLE:   # oracle does not depend on K: train once per seed/session
            _ORACLE[key] = train(copy.deepcopy(m0), *windows(Xtr, Ytr), CAL_EPOCHS, gen)
        M["oracle"] = _ORACLE[key]

        for _ in range(K):
            pl = predict(M["replacement"], Xtr)
            M["replacement"] = train(M["replacement"], *windows(Xtr, pl), ST_EPOCHS, gen)

            pl = predict(M["guard"], Xtr)
            cand = train(copy.deepcopy(M["guard"]), *windows(Xtr, pl), ST_EPOCHS, gen)
            o = predict(cand, Xtr)
            if o.var(0).mean() >= 0.9 * ref.var(0).mean() and corr(o, ref) >= 0.9:
                M["guard"] = cand

            pl = predict(M["fixed_budget"], Xtr)
            xw, yw = windows(Xtr, pl)
            bx = torch.cat(bank_x + [xw])
            by = torch.cat(bank_y + [yw])
            n = min(len(xw) // 2, len(x0w), len(bx))
            i0 = torch.randperm(len(x0w), generator=gen)[:n]
            ip = torch.randperm(len(bx), generator=gen)[:n]
            M["fixed_budget"] = train(M["fixed_budget"], torch.cat([x0w[i0], bx[ip]]),
                                      torch.cat([y0w[i0], by[ip]]), ST_EPOCHS, gen)
        xw, yw = windows(Xtr, predict(M["fixed_budget"], Xtr))
        bank_x.append(xw)
        bank_y.append(yw)

        P0 = predict(m0, Xev)
        for k in STRATS:
            P = predict(M[k], Xev)
            out[k]["r2"].append(r2(Yev, P))
            out[k]["var"].append(P.var(0).mean() / P0.var(0).mean())
            out[k]["gains"].append(direction_gains(Yev, P))
    return out


def summarize(results_by_K, out_dir, tag="Simulated data, GRU decoder"):
    os.makedirs(out_dir, exist_ok=True)
    tab = {}
    for K, res in results_by_K.items():
        tab[K] = {}
        for k in STRATS:
            tab[K][k] = dict(
                r2=np.mean([np.mean(r[k]["r2"]) for r in res]),
                var=np.mean([np.mean(r[k]["var"]) for r in res]),
                # direction selectivity: spread of per-direction gains, last session
                spread=np.mean([np.std(r[k]["gains"][-1]) / (np.mean(r[k]["gains"][-1]) + 1e-9)
                                for r in res]),
                gmin=np.mean([np.min(r[k]["gains"][-1]) for r in res]),
                gmax=np.mean([np.max(r[k]["gains"][-1]) for r in res]),
                diverged=int(sum(np.sum(np.array(r[k]["var"]) > 3) for r in res)),
                curve=np.mean([r[k]["r2"] for r in res], 0))
    K1 = list(results_by_K)[0]
    Ks = list(results_by_K)
    L = [f"{tag}: mean decoding R^2 over held-out sessions ({len(SEEDS)} seeds)",
         f"frozen {tab[K1]['frozen']['r2']:.3f} | oracle {tab[K1]['oracle']['r2']:.3f}", "",
         "rounds/session | " + " | ".join(f"{K:>5}" for K in Ks)]
    for k in ["replacement", "guard", "fixed_budget"]:
        L.append(f"{k:14s} | " + " | ".join(f"{tab[K][k]['r2']:.3f}" for K in Ks))
    L += ["", "Output variance relative to frozen decoder"]
    for k in ["replacement", "guard", "fixed_budget"]:
        L.append(f"{k:14s} | " + " | ".join(f"{tab[K][k]['var']:.2f} " for K in Ks))
    L += ["", "Sessions where output variance exceeded 3x the frozen decoder's (divergence), summed over seeds"]
    for k in ["replacement", "guard", "fixed_budget"]:
        L.append(f"{k:14s} | " + " | ".join(f"{tab[K][k]['diverged']:>5}" for K in Ks))
    L += ["", "Direction gains in the last session (min / max over 8 directions; spread = std/mean)"]
    for k in STRATS:
        L.append(f"{k:14s} | " + " | ".join(
            f"{tab[K][k]['gmin']:.2f}/{tab[K][k]['gmax']:.2f} ({tab[K][k]['spread']:.2f})" for K in Ks))
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(out_dir, "results_rnn.txt"), "w").write(txt + "\n")

    col = {"frozen": "#888888", "oracle": "#222222", "replacement": "#d1495b",
           "fixed_budget": "#2e86ab", "guard": "#edae49"}
    lab = {"frozen": "Frozen (day-0)", "oracle": "Oracle (labels)",
           "replacement": "Total replacement", "fixed_budget": "Fixed-budget accumulation",
           "guard": "Label-free guard"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for k in STRATS:
        ls = "--" if k in ("frozen", "oracle") else "-"
        ax[0].plot(Ks, [tab[K][k]["r2"] for K in Ks], ls, marker="o", color=col[k], label=lab[k])
    ax[0].set_xscale("log")
    ax[0].set_xticks(Ks)
    ax[0].set_xticklabels(Ks)
    ax[0].set_xlabel("Self-training rounds per session")
    ax[0].set_ylabel("Mean decoding R²")
    ax[0].set_title("GRU decoder: more self-training → collapse")
    ax[0].legend(fontsize=8, frameon=False)
    Kmax = Ks[-1]
    for k in STRATS:
        ls = "--" if k in ("frozen", "oracle") else "-"
        c = tab[Kmax][k]["curve"]
        ax[1].plot(range(1, len(c) + 1), c, ls, color=col[k])
    ax[1].set_xlabel("Session (days after calibration)")
    ax[1].set_title(f"Across sessions, {Kmax} rounds/session")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, -0.02, f"{tag}: noise augmentation σ={NOISE}, weight decay {WD}. "
             f"Mean of {len(SEEDS)} seeds.", ha="center", fontsize=8, color="#555555")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "selftrain_rnn.png"), dpi=200, bbox_inches="tight")


def main(out_dir):
    res = {}
    for K in ROUNDS:
        t = time.time()
        res[K] = [run(sd, K) for sd in SEEDS]
        print(f"K={K} done in {time.time() - t:.0f}s", flush=True)
    summarize(res, out_dir)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "assets")
