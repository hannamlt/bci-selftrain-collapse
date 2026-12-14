"""
Self-training collapse in a drifting BCI decoder (simulated data).

Question: if a neural decoder keeps updating itself on its own predictions
(no labels after day 0), does it collapse, and can a label-free guard catch it?

Setup
- 96 Poisson units, log-linear cosine tuning to 2D hand velocity.
- 15 sessions. Between sessions: preferred directions rotate, baselines and
  gains shift, a few units are replaced (turnover).
- Ridge decoder calibrated WITH labels on session 0 only.
- Each later session: first half = unlabeled data the decoder may train on,
  second half = held-out evaluation (true velocity, R^2).

Strategies
- frozen       : day-0 decoder, never updated (features z-scored per session)
- oracle       : refit with true labels every session (upper bound)
- replacement  : refit only on its own pseudo-labels, K rounds per session
- fixed_budget : each refit uses half day-0 labeled data, half pseudo-labeled
                 data accumulated from past sessions
- guard        : replacement, but an update is rejected if its output variance
                 drops below 0.9x the frozen decoder's, or its correlation with
                 the frozen decoder's output drops below 0.9

Usage: python3 selftrain_collapse.py [output_dir]   (default: assets)
"""
import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_UNITS = 96
N_SESSIONS = 15
T = 3000            # time bins per session (half train, half eval)
LAMBDA = 100.0       # ridge penalty
ROUNDS = [1, 5, 20, 50]
SEEDS = [0, 1, 2]
STRATS = ["frozen", "oracle", "replacement", "fixed_budget", "guard"]


def velocity(T, rng):
    """Smooth 2D velocity: AR(1) process, unit variance per dimension."""
    v = np.zeros((T, 2))
    a = 0.95
    for t in range(1, T):
        v[t] = a * v[t - 1] + np.sqrt(1 - a**2) * rng.standard_normal(2)
    return v


def new_units(n, rng):
    return dict(theta=rng.uniform(0, 2 * np.pi, n),
                base=rng.normal(np.log(0.5), 0.3, n),
                gain=rng.uniform(0.4, 0.9, n))


def drift(u, rng):
    u = {k: v.copy() for k, v in u.items()}
    u["theta"] += 0.05 + rng.normal(0, 0.10, N_UNITS)   # global + per-unit rotation
    u["base"] += rng.normal(0, 0.10, N_UNITS)
    u["gain"] *= np.exp(rng.normal(0, 0.10, N_UNITS))
    turn = rng.choice(N_UNITS, 3, replace=False)          # unit turnover
    fresh = new_units(3, rng)
    for k in u:
        u[k][turn] = fresh[k]
    return u


def record(u, T, rng):
    v = velocity(T, rng)
    pd = np.stack([np.cos(u["theta"]), np.sin(u["theta"])], 1)   # (N, 2)
    rate = np.exp(u["base"] + u["gain"] * (v @ pd.T))
    counts = rng.poisson(rate)
    # light smoothing (3-bin boxcar), sqrt transform, z-score per session
    k = np.ones(3) / 3
    x = np.apply_along_axis(lambda c: np.convolve(c, k, "same"), 0, np.sqrt(counts))
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    return x, v


def ridge(X, Y):
    return np.linalg.solve(X.T @ X + LAMBDA * np.eye(X.shape[1]), X.T @ Y)


def r2(Y, P):
    return np.mean(1 - ((Y - P) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0))


def corr(a, b):
    return np.mean([np.corrcoef(a[:, d], b[:, d])[0, 1] for d in range(a.shape[1])])


def run(seed, K, sessions=None):
    """sessions: optional list of (X, Y) per session (e.g. real data); simulated if None."""
    rng = np.random.default_rng(seed)
    if sessions is None:
        units = new_units(N_UNITS, rng)
        sessions = []
        for s in range(N_SESSIONS):
            if s > 0:
                units = drift(units, rng)
            sessions.append(record(units, T, rng))

    X0, Y0 = sessions[0]
    W0 = ridge(X0, Y0)
    W = {k: W0.copy() for k in STRATS}
    pseudo_bank = []                     # (X, pseudo-labels) for fixed_budget
    scores = {k: [] for k in STRATS}
    var_ratio = {k: [] for k in STRATS}

    for s in range(1, len(sessions)):
        X, Y = sessions[s]
        h = len(X) // 2
        Xtr, Ytr, Xev, Yev = X[:h], Y[:h], X[h:], Y[h:]
        ref = Xtr @ W0                    # frozen decoder output (label-free anchor)

        W["oracle"] = ridge(Xtr, Ytr)

        for _ in range(K):
            W["replacement"] = ridge(Xtr, Xtr @ W["replacement"])

            cand = ridge(Xtr, Xtr @ W["guard"])
            out = Xtr @ cand
            if out.var(0).mean() >= 0.9 * ref.var(0).mean() and corr(out, ref) >= 0.9:
                W["guard"] = cand

            pl = Xtr @ W["fixed_budget"]
            bank = pseudo_bank + [(Xtr, pl)]
            Xp = np.vstack([b[0] for b in bank])
            Yp = np.vstack([b[1] for b in bank])
            n = min(h // 2, len(X0), len(Xp))
            i0 = rng.choice(len(X0), n, replace=False)
            ip = rng.choice(len(Xp), n, replace=False)
            W["fixed_budget"] = ridge(np.vstack([X0[i0], Xp[ip]]),
                                      np.vstack([Y0[i0], Yp[ip]]))
        pseudo_bank.append((Xtr, Xtr @ W["fixed_budget"]))

        for k in STRATS:
            P = Xev @ W[k]
            scores[k].append(r2(Yev, P))
            var_ratio[k].append(P.var(0).mean() / (Xev @ W0).var(0).mean())
    return scores, var_ratio


def main(out):
    os.makedirs(out, exist_ok=True)
    table = {}
    curves = {}
    for K in ROUNDS:
        res = [run(sd, K) for sd in SEEDS]
        table[K] = {k: np.mean([np.mean(r[0][k]) for r in res]) for k in STRATS}
        table[K]["_var"] = {k: np.mean([np.mean(r[1][k]) for r in res]) for k in STRATS}
        curves[K] = {k: np.mean([r[0][k] for r in res], 0) for k in STRATS}

    lines = ["Mean decoding R^2 over sessions 1-14 (3 seeds)",
             f"frozen {table[1]['frozen']:.3f} | oracle {table[1]['oracle']:.3f}", "",
             "rounds/session | " + " | ".join(f"{K:>5}" for K in ROUNDS)]
    for k in ["replacement", "guard", "fixed_budget"]:
        lines.append(f"{k:14s} | " + " | ".join(f"{table[K][k]:.3f}" for K in ROUNDS))
    lines += ["", "Output variance relative to frozen decoder (collapse signature)"]
    for k in ["replacement", "guard", "fixed_budget"]:
        lines.append(f"{k:14s} | " + " | ".join(f"{table[K]['_var'][k]:.2f} " for K in ROUNDS))
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(out, "results.txt"), "w").write(txt + "\n")

    # Figure: left = R^2 vs rounds; right = R^2 across sessions at K=50
    col = {"frozen": "#888888", "oracle": "#222222", "replacement": "#d1495b",
           "fixed_budget": "#2e86ab", "guard": "#edae49"}
    lab = {"frozen": "Frozen (day-0)", "oracle": "Oracle (labels)",
           "replacement": "Total replacement", "fixed_budget": "Fixed-budget accumulation",
           "guard": "Label-free guard"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for k in STRATS:
        ys = [table[K][k] for K in ROUNDS]
        ls = "--" if k in ("frozen", "oracle") else "-"
        ax[0].plot(ROUNDS, ys, ls, marker="o", color=col[k], label=lab[k])
    ax[0].set_xscale("log")
    ax[0].set_xticks(ROUNDS)
    ax[0].set_xticklabels(ROUNDS)
    ax[0].set_xlabel("Self-training rounds per session")
    ax[0].set_ylabel("Mean decoding R²")
    ax[0].set_title("More self-training → collapse")
    ax[0].legend(fontsize=8, frameon=False)
    Kmax = ROUNDS[-1]
    for k in STRATS:
        ls = "--" if k in ("frozen", "oracle") else "-"
        ax[1].plot(range(1, N_SESSIONS), curves[Kmax][k], ls, color=col[k])
    ax[1].set_xlabel("Session (days after calibration)")
    ax[1].set_title(f"Across sessions, {Kmax} rounds/session")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, -0.02, "Simulated data: 96 Poisson units, drifting tuning, linear ridge decoder, "
             "offline. Mean of 3 seeds.", ha="center", fontsize=8, color="#555555")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "selftrain_collapse.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "assets")
