"""
Side observation: self-training amplifies train/inference mismatch.

The GRU is trained on 20-bin windows (fresh hidden state). If its pseudo-labels
come from the SAME regime (windowed prediction), total-replacement
self-training shrinks smoothly (collapse). If they come from a DIFFERENT regime
(one long continuous pass, hidden state carried through, as in deployment),
the decoder first shrinks, then diverges: its output variance explodes and R^2
goes strongly negative.

Total replacement, 5 rounds per session, 15 sessions, 3 seeds.
Usage: python3 mismatch_divergence.py   (about 2 minutes)
"""
import copy
import numpy as np
import torch

import selftrain_rnn as m
from selftrain_collapse import new_units, drift, record, r2


def run(seed, continuous_pl, K=5, nsess=15):
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    units = new_units(96, rng)
    S = []
    for s in range(nsess):
        if s:
            units = drift(units, rng)
        S.append(record(units, 3000, rng))
    m0 = m.train(m.GRUDecoder(), *m.windows(*S[0]), m.CAL_EPOCHS, gen)
    model = copy.deepcopy(m0)
    pl_fn = m.predict_continuous if continuous_pl else m.predict
    r2s, vars_ = [], []
    for s in range(1, nsess):
        X, Y = S[s]
        h = len(X) // 2
        for _ in range(K):
            model = m.train(model, *m.windows(X[:h], pl_fn(model, X[:h])), m.ST_EPOCHS, gen)
        P, P0 = m.predict(model, X[h:]), m.predict(m0, X[h:])
        r2s.append(r2(Y[h:], P))
        vars_.append(P.var(0).mean() / P0.var(0).mean())
    return np.array(r2s), np.array(vars_)


if __name__ == "__main__":
    for label, cont in [("windowed pseudo-labels (consistent)", False),
                        ("continuous pseudo-labels (mismatched)", True)]:
        print(label)
        for seed in [0, 1, 2]:
            r, v = run(seed, cont)
            print(f"  seed {seed}: R^2 sessions 1/5/10/14 = "
                  f"{r[0]:.2f} / {r[4]:.2f} / {r[9]:.2f} / {r[13]:.2f}; "
                  f"output variance vs frozen, session 14 = {v[13]:.2f}")
