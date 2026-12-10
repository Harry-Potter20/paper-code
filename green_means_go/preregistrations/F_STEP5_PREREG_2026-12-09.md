---
status: PRE-REGISTERED 2026-12-09 (owner "go"), before any step-5 output exists. The only ECG-FM run so far is a load/smoke test on random input (no data).
platform: HF Jobs (L4). Same cohorts, preprocessing, SR-red definition, splits, readout architecture, bootstrap and decision rule as step 3b.
motivation: two desk rejections (BJSM: priority; J Electrocardiol: "lack of significant novelty"). The main stated limitation is a single model.
  Step 5 tests whether the step-3b result (a criteria-labelled readout on frozen features cuts athlete false alarms at matched sensitivity)
  holds on a second, architecturally different ECG foundation model.
---

# F step 5: replication of the criteria-labelled readout on a second foundation model (ECG-FM)

## Model (fixed now)
- **ECG-FM** (Wang lab; `wanglab/ecg-fm`, MIT): wav2vec 2.0 transformer, 90.4M parameters, self-supervised pretraining (W2V+CMSC+RLM) on
  MIMIC-IV-ECG and PhysioNet 2021, then fine-tuned on MIMIC-IV-ECG machine-statement labels (17 findings). Checkpoint
  `mimic_iv_ecg_finetuned.pt`, loaded with fairseq-signals `build_model_from_checkpoint`. Contrast with ECGFounder: CNN, supervised on ~10M ECGs.
- **Input:** the same preprocessed 10-s, 500-Hz, band-passed ECGs as steps 1–3b, each lead z-scored, cut into two non-overlapping 5-s
  segments (ECG-FM's input length). Embedding = ECG-FM's own pooling (mean of non-zero encoder outputs, 768-d), averaged over the two
  segments. Finding probabilities are aggregated per ECG with ECG-FM's published per-label rule (max or mean, from its quickstart).

## Methods (fixed now)
- **M0-FM (the model's own conventional output):** the maximum, over ECG-FM's 15 finding labels, of the per-ECG probability, excluding
  "Sinus rhythm" and "Poor data quality". ECG-FM has no single "abnormal ECG" output; this is its closest equivalent, and it includes its
  conventional "Bradycardia" and "1st degree AV block" findings, which are green findings in athletes.
- **M3-FM (criteria-labelled readout):** identical to step 3b's M3: MLP on the frozen 768-d embedding (1 hidden layer, 256 units, dropout
  0.2), labels SR-red vs normal/green-only (other-red excluded), PTB-XL folds 1–6 train, fold 7 early stopping, seeds 0, 1, 2.
- **Secondary:** the linear criteria head (logistic, as in step 3b) on ECG-FM features.

## Hypothesis (primary: seed 0; same rule as F3b-H1)
**F5-H1.** At the threshold giving 90% SR-red sensitivity on PTB-XL fold 8 (set separately for each method): pooled athlete false-alarm rate
M3-FM ≤ 0.5 × M0-FM, with the 95% cluster-bootstrap interval of the difference (M3-FM − M0-FM) below 0, **and** M3-FM's PTB-XL folds 9–10
SR-red sensitivity ≥ M0-FM's − 0.02, **and** Chapman/Ningbo SR-red sensitivity ≥ 0.80.
- **Robust** (reported) if all three seeds pass.

## Secondary (reported, no decision)
- **Clinical units, both models:** per 1,000 athletes screened, referrals = (1 − p) × athlete false-alarm rate + p × sensitivity, and missed
  screening-relevant ECGs = p × (1 − sensitivity), for p ∈ {0.5%, 1%, 2%} (an illustrative grid, not an estimate of prevalence). Computed for
  ECGFounder's M0/M3 (from step 3b's saved per-ECG outputs) and ECG-FM's M0-FM/M3-FM.
- Cross-model agreement: of the athlete ECGs each model's M0 flags, the share both flag; same for M3.

## Consequence (fixed now)
- PASS → the paper reports the fix on two architecturally different foundation models, and frames the finding as one about reference labels
  rather than one model.
- FAIL → reported plainly as model-specific; the paper keeps ECGFounder as the primary result and states that the fix did not replicate on
  ECG-FM.

## Disclosures (fixed now)
- **Pretraining overlap:** ECG-FM's self-supervised pretraining used PhysioNet 2021, which contains PTB-XL, Chapman and Ningbo, without
  labels. The paper excluded HuBERT-ECG for training-data overlap with both non-athlete test sets; ECG-FM is admitted here because (i) its
  overlap is unlabelled pretraining only, (ii) the primary endpoint (athlete false alarms) uses the Norwegian and PF12RED athletes, which are
  not in PhysioNet 2021, and (iii) the readout is trained on PTB-XL in both models by design. The Chapman/Ningbo sensitivity guard is
  therefore **not independent** for ECG-FM, and is reported with that caveat.
- ECG-FM's input is 5 s; ECGFounder's is 10 s. Segment averaging is the pre-specified bridge.
- Same small athlete sets as before (26 endurance athletes + 52 footballers, 182 ECGs).

## Log
- 2026-12-09: smoke test (random input only) confirmed loading: 17 finding logits, 768-d embedding, 90.4M parameters.
- 2026-12-09: launched HF job 6b19b9d0521aa6716e04eb7a (L4).
- 2026-12-09: first launch died on a transient HTTP 502 while loading cohorts (no output); relaunched 6b19cac7521aa6716e05198d.

## RESULT (2026-12-10, job 6b1a0f2a; earlier runs 6b19b9d0 and 6b19cac7 died on PhysioNet 502s before any model code ran.
## Fix: network retry plus the S3 mirror only; the imported f3_job.py is unchanged)
- **F5-H1 PRIMARY (seed 0): PASS.**
  - Pooled athlete false-alarm rate: M3-FM 0.275 vs M0-FM 0.835. Difference −0.560 [−0.652, −0.468], ratio 0.33 ≤ 0.5.
  - PTB-XL folds 9–10 SR-red sensitivity: 0.890 vs 0.902 (≥ 0.882 needed).
  - Chapman SR-red sensitivity: 0.982.
- **Robust: NO (2 of 3 seeds).** Seed 2 passes. Seed 1 misses only the sensitivity margin (0.880 vs 0.882 needed); its false-alarm cut is the same (0.269, diff −0.566 [−0.665, −0.467]).
- Linear readout on ECG-FM: athlete false-alarm rate 0.308 at sensitivity 0.888 (reported).
- Referrals per 1,000 athletes screened, p = 1% (missed in brackets):
  - ECG-FM: M0 836 (0.98) → M3 281 (1.10).
  - ECGFounder: M0 531 (1.06) → M3 183 (1.25).
  - The grid at p = 0.5% and 2% tells the same story.
- Cross-model agreement on athlete flags (Jaccard, n = 182): M0 0.59; M3 0.30.
- **Consequence as fixed:** the paper reports the fix on two architecturally different foundation models and frames the finding as one about reference labels. It states the 2/3-seed robustness and the seed-1 sensitivity miss plainly.
