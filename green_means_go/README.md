# Green means go — code, pre-registrations and outputs

The study ran in seven pre-registered steps; every hypothesis is reported, including those that failed.

| step | pre-registration | code | results |
|---|---|---|---|
| 1 (over-call; P1) | `P1_V1_2026-10-07.md`, `preregistrations/F_STEP1_PREREG_2026-11-10.md` | `p1_overcall_job.py`, `jobs/f1_kernel.py`, `jobs/f1b_kernel.py` | `p1_v1_2026-10-07.json`, `results/f1.json`, `results/f1b.json` |
| 2 (cheap fixes) | `P1_V2_READOUT_2026-10-09.md`, `preregistrations/F_STEP2_PREREG_2026-11-10.md` | `p1_readout_job.py`, `jobs/f2_kernel.py` | `results/f2.json` |
| 3 (screening-anchored operating curves) | `preregistrations/F_STEP3_PREREG_2026-11-16.md` | `jobs/f3_job.py` | `results/f3.json`, `results/per_ecg_step3.csv` |
| 3b (confirmatory, held-out thresholds) | `preregistrations/F_STEP3B_PREREG_2026-11-16.md` | `jobs/f3_job.py` (`F3B=1`) | `results/f3b.json`, `results/per_ecg_step3b.csv` |
| 5 (replication on ECG-FM) | `preregistrations/F_STEP5_PREREG_2026-12-09.md` | `jobs/f5_ecgfm_job.py` (imports `f3_job.py`) | `results/f5.json`, `results/per_ecg_step5.csv` |
| 6 (label-swap control, both models) | `preregistrations/F_STEP6_PREREG_2026-12-10.md` | `jobs/f6_labelswap_job.py` (imports `f3_job.py` and `f5_ecgfm_job.py`) | `results/f6.json`, `results/per_ecg_step6.csv` |
| 7 / 7b (heart-rate subspace in ECGFounder; 7b with random + matched-variance controls and a Chapman/Ningbo check) | `preregistrations/F_STEP7_MECH_PREREG_2026-12-10.md` | `jobs/f7_mech_job.py`, `jobs/f7b_mech_job.py` | `results/f7.json`, `results/f7b.json` |

Figures: `figs.py` (reads the result files). Jobs ran on Kaggle (steps 1–2) and Hugging Face Jobs (steps 3–6); steps 5–6 expect `f3_job.py` and `f5_ecgfm_job.py` on the import path (`/mnt/code/athlete_ecg` in our runs). ECG-FM is loaded with fairseq-signals (`wanglab/ecg-fm`, MIT);
the PTB-XL and Chapman/Ningbo paths in the scripts point to our storage mount and must be changed to your copy.
