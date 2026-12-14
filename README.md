# Does self-training collapse a drifting BCI decoder?

A minimal simulation of what happens when a brain-computer interface decoder keeps updating itself on its own predictions, and whether a label-free check can catch it.

![Results](assets/selftrain_collapse.png)

## Motivation

Neural recordings drift from day to day, so BCI decoders need recalibration. Recalibrating with labeled data interrupts the user. A natural alternative is to let the decoder update itself on unlabeled data from everyday use, and foundation-model approaches to BCI are moving in this direction.

A model that retrains on its own outputs is exactly the setting where **model collapse** happens. In my NeurIPS 2026 workshop paper (*Feature Selective Model Collapse in Stable Diffusion: Total Replacement versus Fixed-Budget Training*), I studied this loop in generative models. Here I apply the same two training protocols to a neural decoder.

**Question:** in a self-updating decoder, what keeps the loop from collapsing, and can you detect collapse without labels?

## Setup

- **Data:** 96 simulated Poisson units, log-linear cosine tuning to 2D velocity, 15 sessions.
- **Drift between sessions:** preferred directions rotate, baselines and gains shift, and 3 units are replaced (turnover).
- **Decoder:** ridge regression, calibrated with labels on session 0 only. Features are z-scored per session.
- **Protocol:** in each later session, the first half is unlabeled data the decoder may train on, and the second half is held out for evaluation against true velocity (R²).

| Strategy | What it does |
|---|---|
| Frozen | Day-0 decoder, never updated |
| Oracle | Refit with true labels every session (upper bound) |
| Total replacement | Refit only on its own pseudo-labels, K rounds per session |
| Fixed-budget accumulation | Each refit uses half day-0 labeled data and half accumulated pseudo-labels |
| Label-free guard | Total replacement, but an update is rejected if its output variance drops below 0.9x the frozen decoder's, or its correlation with the frozen decoder's output drops below 0.9 |

## Results

Mean decoding R² over sessions 1 to 14, averaged over 3 seeds (frozen 0.692, oracle 0.927):

| Self-training rounds per session | 1 | 5 | 20 | 50 |
|---|---|---|---|---|
| Total replacement | 0.713 | 0.686 | 0.528 | **0.317** |
| Label-free guard | 0.713 | 0.708 | 0.706 | 0.706 |
| Fixed-budget accumulation | 0.700 | 0.697 | 0.694 | 0.696 |

Output variance relative to the frozen decoder, which is the collapse signature:

| Self-training rounds per session | 1 | 5 | 20 | 50 |
|---|---|---|---|---|
| Total replacement | 0.90 | 0.69 | 0.33 | **0.14** |
| Label-free guard | 0.91 | 0.87 | 0.86 | 0.86 |
| Fixed-budget accumulation | 1.00 | 0.98 | 0.99 | 0.99 |

**What it shows:**

1. **A little self-training helps; a lot collapses.** One round adds about +0.02 R², acting as extra regularization on drifted channels. At 50 rounds per session, the decoder's output shrinks to 14% of its original variance and R² falls well below the frozen decoder.
2. **Keeping real data, or guarding updates, prevents collapse but does not adapt.** Fixed-budget accumulation and the label-free guard both stay at roughly the frozen decoder's level.
3. **No strategy closes the gap to the oracle (0.69 vs 0.93), and the gap grows with drift** (right panel). Re-labeling its own outputs gives the decoder no new information about the changed mapping. Useful self-supervision has to bring in new information, not just reuse the decoder's own predictions.

## Why it collapses

For a ridge decoder, refitting on its own outputs gives

W' = (XᵀX + λI)⁻¹ XᵀX · W

so every direction of W is multiplied by a factor sᵢ / (sᵢ + λ) < 1, where sᵢ are the eigenvalues of XᵀX. The output shrinks geometrically with each update. This is collapse in its simplest form: no single update looks dramatic, but they compound.

## Limitations

This is an exploratory simulation, not evidence about any real device.

- Simulated data, not real neural recordings.
- Linear decoder; nonlinear decoders may collapse differently (for example, some output modes dropping out rather than uniform shrinkage).
- Offline only: no closed-loop feedback, so user adaptation to the decoder is not modeled.
- Guard thresholds are hand-set.

## Next steps

- **Real data:** run the same pipeline on multi-session recordings from the FALCON benchmark.
- **Nonlinear decoders:** RNN and transformer decoders.
- **Self-supervision that adds information:** task-structure priors and retrospective intent inference (as in ReFIT), or latent-dynamics alignment across days (as in NoMAD). Measure how much of the oracle gap each one closes while staying collapse-free.
- **Calibrate the guard:** treat label-free signals (output variance, agreement with an anchor, representation drift) as early warnings, and measure false alarms against missed collapses.

## Run it

```bash
pip install -r requirements.txt
python3 selftrain_collapse.py
```

Runs in about 20 seconds on a laptop CPU and writes the figure and `results.txt` to `assets/`.

## Author

Hanna Malet, MEng Biomedical Engineering, Cornell University
