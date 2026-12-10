---
status: PRE-REGISTERED 2026-12-10, before any step-6 output exists (goal from owner: "push the paper even further").
platform: HF Jobs (L4). Same cohorts, preprocessing, splits, readout architecture, thresholds and bootstrap as steps 3b and 5.
motivation: the paper's central claim is that the false alarms come from the general-population LABELS on the output, not from
  the representation. So far that is inferred, from the step-3b/5 readouts and from a step-2 vs step-3b contrast that differs in
  more than the labels (linear vs MLP, anchoring set, thresholds). Step 6 is the clean test: change ONLY the labels.
---

# F step 6: label-swap control. Does relabelling alone carry the fix?

## Design (fixed now)
For each model (ECGFounder: penultimate 1,024-d features; ECG-FM: 768-d embedding averaged over two 5-s segments, exactly as in
steps 3b and 5), train two readouts that are identical in every respect except the label given to green-only ECGs:
- **M3 (criteria labels)** is identical to steps 3b and 5. Positive = screening-red; negative = normal and green-only.
- **M3-GP (general-population labels).** Positive = screening-red and green-only, i.e. green findings labelled abnormal, as hospital
  statement conventions file them. Negative = normal.

Everything else is shared:
- the training ECGs (PTB-XL folds 1–6 restricted to screening-red, normal and green-only; other-red excluded in both);
- early stopping on fold 7 (by AUROC against each readout's own labels);
- MLP (one hidden layer of 256 units, dropout 0.2);
- seeds 0, 1 and 2;
- the threshold for 90% screening-red sensitivity on fold 8.

Both readouts are thresholded on the same screening-red ECGs, so they are compared at matched sensitivity.

## Hypothesis (primary: seed 0, each model separately)
**F6-H1.** At the fold-8 threshold for 90% screening-red sensitivity, the pooled athlete false-alarm rate (26 Norwegian + 156 PF12RED
recordings, athlete-level cluster bootstrap) of M3-GP exceeds M3's by ≥ 0.15, with the 95% paired cluster-bootstrap interval of
(M3-GP − M3) above 0.
- PASS on both models → "the labels carry the fix" is shown directly.
- PASS on one model → reported as model-specific.
- **Robust** (reported) if all three seeds pass.

## Secondary (reported, no decision)
- M3-GP vs the model's own output (M0) on athlete false alarms: does general-population labelling of a fresh readout reproduce the
  default output's over-call?
- PTB-XL folds 9–10 and Chapman/Ningbo screening-red sensitivity, and green-only / normal false alarms, for both readouts.
- Reproduction check: M3 seed 0 should reproduce steps 3b and 5 (athlete false-alarm rate 0.176 for ECGFounder, 0.275 for ECG-FM,
  up to GPU nondeterminism). A difference > 0.03 is reported as a deviation.

## Consequence (fixed now)
- PASS → the paper reports the label-swap as the direct test of the mechanism, replacing the step-2 vs 3b contrast as the main evidence.
- FAIL → the paper drops the claim that the labels alone carry the fix. It keeps the readout result and states that what
  drives it is not isolated.

## Disclosures
- Uses the same small athlete sets as before. The step-6 design was chosen after steps 3b and 5 were known (their M3 results);
  the M3-GP arm and the decision rule are new and fixed here before any M3-GP output exists.
- ECG-FM's unlabelled pretraining overlaps PTB-XL/Chapman (as disclosed in step 5); the primary endpoint uses athletes only.

## Log
- 2026-12-10: launched HF job 6b1a6c27521aa6716e06f413 (L4). f5_ecgfm_job.py (with the retry patch) uploaded to the bucket at code/athlete_ecg/ for import (sha256 e4baa613…); f3_job.py unchanged.

## RESULT (2026-12-10, job 6b1a6c27; 17 min): F6-H1 PASS on BOTH models, robust on all 3 seeds
Training set: 4,686 PTB-XL ECGs, of which 1,077 are green-only (their label is the only difference between the arms).
Rates below are at the fold-8 threshold for 90% screening-red sensitivity.

**ECGFounder.**
- Athlete false alarms: M3-GP 0.687 [0.588, 0.779] vs M3 0.176. Difference +0.511 [+0.415, +0.614]. Seeds 1 and 2: +0.528 and +0.462.
- Matched sensitivity: PTB-XL 0.878 vs 0.875; Chapman 0.969 vs 0.981.
- M3-GP is worse than the model's own output (0.528): +0.159 [+0.088, +0.233].
- Green-only PTB-XL false alarms: 0.734 (M3-GP) vs 0.157 (M3) vs 0.414 (M0).

**ECG-FM.**
- Athlete false alarms: M3-GP 0.846 [0.775, 0.907] vs M3 0.275. Difference +0.571 [+0.476, +0.668]. Seeds 1 and 2: +0.654 and +0.659.
- Matched sensitivity: PTB-XL 0.899 vs 0.890; Chapman 0.987 vs 0.982.
- M3-GP vs the model's own output (0.835): +0.011 [−0.051, +0.078] at seed 0, i.e. it reproduces the default output's over-call.
- Green-only PTB-XL false alarms: 0.639 vs 0.198.

**Reproduction.** M3 seed 0 reproduces steps 3b/5 exactly (0.1758 and 0.2747).

**Consequence as fixed.** The paper reports the label swap as the direct test of the mechanism, replacing the step-2 vs 3b contrast as the main evidence.
