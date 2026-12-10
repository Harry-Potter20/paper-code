---
status: PRE-REGISTERED 2026-12-10 (owner "1 and 3 go"), before any step-7 output exists.
platform: HF Jobs (L4). Cohorts, preprocessing, splits and thresholds imported from step 3b (f3_job.py).
---

# F step 7: the heart-rate direction inside ECGFounder (mechanism)

**Why.** Steps 3b/6 show the error sits in the output labels. ECGFounder's output is a *linear* layer (`dense`) on a 1,024-d pooled feature f, so the
mechanism can be tested exactly: if a single "heart rate" direction in f carries the over-call, removing it before `dense` should remove
much of the athlete false alarm at matched screening-red sensitivity, while a random direction should not.

## Design (fixed now)
- **Features:** f (1,024-d, the input to `dense`) for all step-3b ECGs. Measured heart rate per ECG from step 3b's saved per-ECG table (`hr`,
  NeuroKit2), joined by row order (asserted identical source/group order; abort otherwise).
- **HR direction:** ridge regression hr ~ f (standardised f; alpha by 5-fold CV) on PTB-XL folds 1–6 normal + green-only ECGs; the direction
  ŵ = coefficient vector mapped back to raw-f space, unit-normalised. Probe quality reported (R² on folds 9–10).
- **Intervention:** f' = f − (f·ŵ)ŵ (projection removal), then the model's own `dense` → "abnormal ECG" probability. Threshold for 90%
  screening-red sensitivity re-set on fold 8 exactly as for the model's own output (M0). Same athlete sets and cluster bootstrap.
- **Controls:** 50 random unit directions (seed 0), each removed the same way and re-thresholded.

## Hypotheses
- **MECH-H1 (it is the heart-rate direction):** athlete false-alarm rate after removing ŵ is ≥ 0.15 lower than M0 (52.8%), paired cluster
  bootstrap 95% CI of the difference < 0, at PTB-XL folds 9–10 screening-red sensitivity ≥ M0's − 0.02.
- **MECH-H2 (specific, not any direction):** the ŵ drop exceeds the 95th percentile of the 50 random-direction drops.
- PASS = H1 AND H2. **Reported:** probe R²; green-only PTB-XL false alarms by heart-rate band (<50, 50–59, ≥60) before/after; drop when
  ablating the top-3 HR-ridge PCs instead of one direction; a "dose" curve (remove α·projection for α ∈ {0, 0.25, 0.5, 0.75, 1}).

## Consequence
- PASS → the paper (or a companion) can state that a single, linearly removable heart-rate direction carries much of the over-call.
- FAIL → the HR information is distributed or entangled with screening-relevant signal; reported as such.

## Log
- 2026-12-10: launched job 6b1abb15 (a10g-small), jobs/f7_mech_job.py.

## RESULT (2026-12-10, job 6b1abb15): MECH-H1 FAIL, H2 FAIL as pre-registered. The reported subspace result is striking and needs its own test.
- `dense` reproduces the model output exactly (max |diff| 2e-7). The HR probe on the 1,024-d features: **R² = 0.933** on PTB-XL folds 9–10. Heart rate is linearly encoded, very strongly.
- **Single-direction ablation (the primary): zero effect.** Athlete false alarms 52.75% → 52.75%, diff 0.000; sensitivity unchanged; green-only <50 bpm still 100%. The dose curve is flat. Random directions: mean drop −0.002, p95 0.006. The output head does not read the HR-regression direction.
- **Reported (not pre-registered as a hypothesis): removing the top-3 "HR subspace"** (principal directions of the heart-rate-binned feature means, 45–100 bpm bins, folds 1–6):
  - athlete false alarms **52.8% → 23.1% [14.7, 32.3]** at identical screening-red sensitivity (0.894);
  - green-only PTB-XL ECGs < 50 bpm flagged **100% → 21.6%** (50–59 bpm: 37.8% → 32.4%; ≥ 60: 33.0% → 36.1%).
- **Reading:** heart rate is encoded linearly, but the over-call is not read off that one linear direction. It runs through a small, *nonlinear* heart-rate manifold (the bradycardia "cliff" bends the bin centroids). Projecting out the 3-d subspace spanned by how features change across heart-rate bins removes most of the athlete over-call with no sensitivity cost. The reported result has no random-subspace control and was not the pre-registered test, so it is a lead, not a finding.
- **Next (needs a new pre-registration, F step 7b):** the 3-d HR-centroid subspace ablation as the primary, with 3-d random-subspace controls (×100), a subspace defined on folds 1–6 and tested on athletes, plus a check that removing it does not erase genuinely abnormal bradycardia (< 30 bpm) where present.

## F step 7b: the heart-rate subspace, tested properly (pre-registered 2026-12-10, after step 7's reported lead; owner "#3 go")
**Fixed exactly as in step 7's reported analysis.** V = the top-3 right singular vectors of the centred mean features in heart-rate bins (edges 45, 50, 55, 60, 65, 70, 80, 90, 100 bpm; bins with > 20 ECGs), on PTB-XL folds 1–6 normal + green-only ECGs. Ablation f' = f − (fVᵀ)V before `dense`; threshold re-set on fold 8 (90% screening-red sensitivity).

**New in 7b.**
- **Controls:** 100 random 3-d subspaces (orthonormalised Gaussian, seed 1), and 100 random 3-d subspaces *within the span of the feature covariance's top-50 PCs* (a matched-variance control, so the HR subspace is not winning just by removing high-variance directions).
- **Independent check:** green-only **Chapman/Ningbo** ECGs below 50 bpm, a dataset not used to fit V.

**Hypotheses.**
- **7b-H1:** athlete false alarms fall by ≥ 0.15 vs M0, paired cluster CI < 0, at PTB-XL folds 9–10 screening-red sensitivity ≥ M0 − 0.02.
- **7b-H2:** the drop exceeds the 95th percentile of *both* control families.
- **7b-H3:** the Chapman/Ningbo green-only < 50 bpm flag rate falls by ≥ 0.30.
- **PASS = H1 AND H2 AND H3.**
- **Reported:** dimensions 1–5; Chapman/Ningbo screening-red sensitivity after ablation; PTB-XL SBRAD-labelled ECGs < 40 bpm flag rate before/after (whether profound bradycardia is still called).
- **Disclosure:** the athlete set already showed the effect in step 7's reported analysis, so H1 on athletes is a re-statement. H2 (controls) and H3 (new dataset) carry the confirmatory weight.

## RESULT 7b (2026-12-10, job 6b1ac23d): PASS (H1, H2, H3)
- **H1 (athletes, a re-statement):** false alarms 52.8% → 23.1%; diff −0.297 [−0.384, −0.212]; PTB-XL folds 9–10 screening-red sensitivity unchanged (0.894).
- **H2 (controls):** the drop of 0.297 vs random 3-d subspaces (mean −0.000, p95 0.011) and matched-variance 3-d subspaces from the top-50 PCs (mean 0.008, p95 0.055). The heart-rate subspace is special, not just high-variance.
- **H3 (independent dataset, not used to fit V):** Chapman/Ningbo green-only ECGs < 50 bpm (n = 119) flagged **95.8% → 13.4%** (fall 0.82).
- **Reported:**
  - Chapman/Ningbo screening-red sensitivity 0.971 → 0.944 (−0.027).
  - Profound bradycardia (PTB-XL < 40 bpm, n = 9): still flagged 7/9 (100% → 78%).
  - Dimensions: k = 1 → 28.0%, 2 → 28.0%, 3 → 23.1%, 4 → 19.8%, 5 → 24.2%.
- **Reading:** a 3-dimensional, heart-rate-defined subspace of ECGFounder's penultimate features carries most of its athlete over-call. Projecting it out before the unchanged output layer removes about 56% of false alarms in athletes and 86% in an independent bradycardic non-athlete set, with near-unchanged sensitivity. That is a mechanistic, training-free fix.
  - Together with step 6 (labels), the picture is: the representation encodes heart rate faithfully; the label-trained output reads a *nonlinear* heart-rate manifold as disease.
  - Caveat: a small loss in profound-bradycardia flagging (n = 9) and in Chapman sensitivity (−2.7 points) is the price.
