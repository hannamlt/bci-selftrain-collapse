# Does self-training collapse a drifting BCI decoder?

Simulations of what happens when a brain-computer interface decoder keeps updating itself on its own predictions, with a linear and a recurrent (GRU) decoder, and whether label-free safeguards can catch it. A runner for real multi-day recordings (FALCON M2) is included.

![Linear decoder results](assets/selftrain_collapse.png)

## Motivation

Neural recordings drift from day to day, so BCI decoders need recalibration. Recalibrating with labeled data interrupts the user. A natural alternative is to let the decoder update itself on unlabeled data from everyday use, and foundation-model approaches to BCI are moving in this direction.

A model that retrains on its own outputs is exactly the setting where **model collapse** happens. In my NeurIPS 2026 workshop paper (*Feature Selective Model Collapse in Stable Diffusion: Total Replacement versus Fixed-Budget Training*), I studied this loop in generative models. Here I apply the same two training protocols to neural decoders.

**Question:** in a self-updating decoder, what keeps the loop from collapsing, and can you detect collapse without labels?

## Setup

- **Data:** 96 simulated Poisson units, log-linear cosine tuning to 2D velocity, 15 sessions.
- **Drift between sessions:** preferred directions rotate, baselines and gains shift, and 3 units are replaced (turnover).
- **Decoders:** ridge regression, and a GRU (64 hidden units). Both are calibrated with labels on session 0 only. Features are z-scored per session.
- **Protocol:** in each later session, the first half is unlabeled data the decoder may train on, and the second half is held out for evaluation against true velocity (R²).

| Strategy | What it does |
|---|---|
| Frozen | Day-0 decoder, never updated |
| Oracle | Refit with true labels every session (upper bound) |
| Total replacement | Refit only on its own pseudo-labels, K rounds per session |
| Fixed-budget accumulation | Each refit uses half day-0 labeled data and half accumulated pseudo-labels |
| Label-free guard | Total replacement, but an update is rejected if its output variance drops below 0.9x the frozen decoder's, or its correlation with the frozen decoder's output drops below 0.9 |

## Results 1: linear decoder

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

1. **A little self-training helps; a lot collapses.** One round adds about +0.02 R², acting as extra regularization on drifted channels. At 50 rounds per session, the output shrinks to 14% of its original variance.
2. **Keeping real data, or guarding updates, prevents collapse but does not adapt.** Both stay at roughly the frozen decoder's level.
3. **No strategy closes the gap to the oracle (0.69 vs 0.93), and the gap grows with drift** (right panel). Re-labeling its own outputs gives the decoder no new information about the changed mapping.

**Why it collapses.** For a ridge decoder, refitting on its own outputs gives W' = (XᵀX + λI)⁻¹ XᵀX · W, so every direction of W is multiplied by sᵢ / (sᵢ + λ) < 1, where sᵢ are the eigenvalues of XᵀX. The output shrinks geometrically: no single update looks dramatic, but they compound.

## Results 2: recurrent (GRU) decoder

![GRU decoder results](assets/selftrain_rnn.png)

Fine-tuning a network on its own outputs gives zero gradient by itself, so a nonlinear decoder needs a source of shrinkage to collapse. Here it comes from two standard training choices: input-noise augmentation (σ = 0.5, common in BCI decoders) and weight decay. With noisy inputs, the best fit to the model's own outputs is an attenuated version of them (regression dilution).

Mean decoding R², 3 seeds (frozen 0.696, oracle 0.936):

| Self-training rounds per session | 1 | 5 | 20 |
|---|---|---|---|
| Total replacement | 0.662 | 0.536 | **0.313** |
| Label-free guard | 0.713 | 0.688 | 0.611 |
| Fixed-budget accumulation | 0.713 | 0.653 | 0.635 |

**Direction-selective collapse.** The decoder's gain along 8 movement directions in the last session (spread = std/mean across directions; frozen 0.24, oracle 0.02):

| Self-training rounds per session | 1 | 5 | 20 |
|---|---|---|---|
| Total replacement, spread | 0.30 | 0.72 | **1.57** |
| Total replacement, lowest direction gain | 0.14 | -0.04 | -0.10 |
| Label-free guard, spread | 0.23 | 0.21 | 0.56 |

What changes with a nonlinear decoder:

1. **Even one round hurts** (0.662 vs 0.696 frozen), whereas one round helped the linear decoder.
2. **Collapse is selective.** Some movement directions lose their gain almost entirely while others are kept. This mirrors the feature-selective collapse in my diffusion paper, where some features vanish before others.
3. **The safeguards no longer hold.** Fixed-budget accumulation and the label-free guard both fall below the frozen decoder at 5 and 20 rounds. The guard only checks global output variance and correlation, and a selective collapse can pass both checks; its direction spread grows to 0.56 at 20 rounds.
4. **Long self-training can tip into divergence**: 3 of 42 session evaluations at 20 rounds had output variance above 3x the frozen decoder's.

### Side observation: self-training amplifies train/inference mismatch

The GRU is trained on 20-bin windows. If its pseudo-labels are produced in the same regime, self-training shrinks smoothly. If they come from one long continuous pass with the hidden state carried through (as a deployed decoder would run), the decoder first shrinks, then **diverges** in all 3 seeds (`mismatch_divergence.py`, total replacement, 5 rounds per session):

| | R² session 1 | session 5 | session 10 | session 14 | Output variance, session 14 |
|---|---|---|---|---|---|
| Consistent pseudo-labels (seeds 0/1/2) | 0.89 / 0.88 / 0.87 | 0.57 / 0.54 / 0.59 | 0.37 / 0.39 / 0.43 | 0.22 / 0.29 / 0.24 | 0.28 / 0.42 / 0.26 |
| Mismatched pseudo-labels (seeds 0/1/2) | 0.91 / 0.89 / 0.88 | 0.45 / 0.55 / 0.75 | -12.2 / -1.25 / -0.59 | -1526 / -59.9 / -15.3 | 6.75 / 17.9 / 11.4 |

A small, systematic gap between how a decoder is trained and how it produces its own labels is harmless once, but compounds when the decoder trains on itself. The main GRU results above use consistent (windowed) prediction throughout.

## Real data: FALCON M2

`falcon_m2.py` runs the same strategies on the FALCON M2 benchmark (monkey, 96-channel Utah arrays, 2D finger velocity, 20 ms bins). Each recording day is a session: the decoder is calibrated with labels on the first day, then self-trains on the first half of each later day and is evaluated on the second half.

```bash
pip install -r requirements-falcon.txt
dandi download DANDI:000953          # FALCON M2, about 1 GB
python3 falcon_m2.py --data_dir 000953 --model ridge
python3 falcon_m2.py --data_dir 000953 --model gru
```

The pipeline is tested with `python3 falcon_m2.py --selftest` (synthetic data with the same shapes) and on mock NWB files with the M2 structure. Results on the real data are not in this README yet.

## Limitations

These are exploratory simulations, not evidence about any real device.

- Simulated data so far; the real-data runner is ready but not yet run.
- Offline only: no closed-loop feedback, so user adaptation to the decoder is not modeled.
- The GRU's collapse depends on training choices (noise augmentation, weight decay); the mechanism is general, but the speed is not.
- Guard thresholds are hand-set.

## Next steps

- **Run on FALCON M2** and compare real drift to the simulated drift.
- **A guard that watches per-direction (or per-feature) gain** rather than global variance, since collapse is selective.
- **Self-supervision that adds information:** task-structure priors and retrospective intent inference (as in ReFIT), or latent-dynamics alignment across days (as in NoMAD). Measure how much of the oracle gap each one closes while staying collapse-free.
- **Calibrate label-free early warnings** (output variance, agreement with an anchor, representation drift) against missed collapses and false alarms.

## Run it

```bash
pip install -r requirements.txt
python3 selftrain_collapse.py     # linear decoder, ~20 s
python3 selftrain_rnn.py          # GRU decoder, ~10 min on a laptop CPU
python3 mismatch_divergence.py    # train/inference mismatch, ~2 min
```

Figures and result tables are written to `assets/`.

## Author

Hanna Malet, MEng Biomedical Engineering, Cornell University
