# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["torch==2.5.1", "numpy<2", "pandas", "scipy", "wfdb", "huggingface_hub", "scikit-learn", "openpyxl", "neurokit2", "PyWavelets"]
# ///
"""F_STEP7_MECH_PREREG_2026-12-10: remove ECGFounder's heart-rate direction from the 1,024-d input of its linear `dense` head and test
whether athlete false alarms fall at matched screening-red sensitivity (vs 50 random directions). Cohorts, measurement (hr), forward pass,
splits, thresholds and bootstraps from f3_job.py (bucket copy). Prints F7_PROBE, F7_RESULT, F7_DONE."""
import json, os, sys
os.environ.setdefault("OUT", "/mnt/processed/athlete_ecg/f7")
sys.path.insert(0, "/mnt/code/athlete_ecg")
import numpy as np, pandas as pd, torch
from multiprocessing import Pool
import f5_ecgfm_job  # noqa: F401  (applies PhysioNet retry / S3 fallback)
import f3_job as F3
log, OUT = F3.log, F3.OUT; os.makedirs(OUT, exist_ok=True)


def main():
    items = F3.ptbxl_items() + F3.chapman_items(); nor, _ = F3.norwegian_items(); items += nor
    X, M, meta = [], [], []
    with Pool(F3.NPROC) as pool:
        for k, r in enumerate(pool.imap(F3.load_item, items, chunksize=8)):
            if r is not None: X.append(r[0]); M.append(r[1]); meta.append(r[2])
            if (k + 1) % 4000 == 0: log(f"PROGRESS load {k + 1}/{len(items)}")
    pX, pM, pmeta, _ = F3.pf12red(); X += pX; M += pM; meta += pmeta
    D = pd.DataFrame(meta, columns=["source", "group", "path", "fold", "sex", "cluster", "cohort"]); D = pd.concat([D, pd.DataFrame(M)], axis=1)
    model, labels = F3.load_model(); P, Fe, H = F3.forward_all(model, X); del H
    li = {l: i for i, l in enumerate(labels)}; ab = li["ABNORMAL ECG"]
    W = model.dense.weight.detach().float().cpu().numpy()[ab]; b0 = float(model.dense.bias.detach().float().cpu().numpy()[ab])
    p_chk = 1 / (1 + np.exp(-(Fe @ W + b0))); log(f"dense reproduces model output: max |diff| {np.abs(p_chk - P[:, ab]).max():.2e}")
    ptb = D.source == "ptbxl"; ng = D.group.isin(["normal", "green"]); hr = D.hr.values.astype(float)
    trm = (ptb & D.fold.between(1, 6) & ng & np.isfinite(hr)).values; tem = (ptb & D.fold.isin([9, 10]) & ng & np.isfinite(hr)).values
    from sklearn.linear_model import RidgeCV
    mu, sd = Fe[trm].mean(0), Fe[trm].std(0) + 1e-6
    rg = RidgeCV(alphas=np.logspace(-2, 4, 13), cv=5).fit((Fe[trm] - mu) / sd, hr[trm])
    r2 = float(rg.score((Fe[tem] - mu) / sd, hr[tem])); w = rg.coef_ / sd; w = w / np.linalg.norm(w)
    print("F7_PROBE " + json.dumps({"r2_test": round(r2, 4), "alpha": float(rg.alpha_)}), flush=True)
    thr_mask = (ptb & (D.fold == 8) & (D.group == "sr_red")).values; test_red = (ptb & D.fold.isin([9, 10]) & (D.group == "sr_red")).values
    nor_n = ((D.source == "norwegian") & (D.group == "normal")).values; pf = (D.source == "pf12red").values; ath = nor_n | pf; cl = D.cluster[ath].tolist()
    gtest = (ptb & D.fold.isin([9, 10]) & (D.group == "green")).values

    def score(F):
        return 1 / (1 + np.exp(-(F @ W + b0)))
    def evaluate(s):
        t = float(np.quantile(s[thr_mask], 0.10)); fl = (s[ath] > t).astype(float)
        bands = {}
        for nm, (lo, hi) in {"<50": (0, 50), "50-59": (50, 60), ">=60": (60, 999)}.items():
            m = gtest & (hr >= lo) & (hr < hi); bands[nm] = round(float((s[m] > t).mean()), 4) if m.any() else None
        return {"thr": t, "sens_ptb_test": round(float((s[test_red] > t).mean()), 4), "afa": F3.cluster_boot(fl, cl), "flags": fl, "green_by_hr": bands}
    def ablate(F, u, a=1.0): return F - a * np.outer(F @ u, u)
    base = evaluate(score(Fe)); abl = evaluate(score(ablate(Fe, w)))
    diff = F3.paired_diff_boot(abl["flags"], base["flags"], cl)
    rng = np.random.default_rng(0); rnd = []
    for _ in range(50):
        u = rng.standard_normal(Fe.shape[1]); u /= np.linalg.norm(u); rnd.append(base["afa"][0] - evaluate(score(ablate(Fe, u)))["afa"][0])
    drop = base["afa"][0] - abl["afa"][0]
    # top-3 PCs of the ridge-relevant subspace: PCs of Fe restricted to HR-predictive directions (approximation: PCs of hr-binned means)
    bins = np.digitize(hr[trm], [45, 50, 55, 60, 65, 70, 80, 90, 100]); means = np.stack([Fe[trm][bins == k].mean(0) for k in np.unique(bins) if (bins == k).sum() > 20])
    U, _, _ = np.linalg.svd(means - means.mean(0), full_matrices=False); V = np.linalg.svd(means - means.mean(0), full_matrices=False)[2][:3]
    F3p = Fe - (Fe @ V.T) @ V; top3 = evaluate(score(F3p))
    dose = {str(a): evaluate(score(ablate(Fe, w, a)))["afa"][0] for a in (0.0, 0.25, 0.5, 0.75, 1.0)}
    res = {"probe_r2": round(r2, 4), "M0": {k: v for k, v in base.items() if k != "flags"}, "ablated": {k: v for k, v in abl.items() if k != "flags"},
           "diff_ablated_minus_M0": diff, "drop": round(drop, 4), "random_drop_p95": round(float(np.percentile(rnd, 95)), 4),
           "random_drop_mean": round(float(np.mean(rnd)), 4), "top3_subspace": {k: v for k, v in top3.items() if k != "flags"}, "dose_afa": dose}
    res["H1"] = bool(drop >= 0.15 and diff[1][1] < 0 and abl["sens_ptb_test"] >= base["sens_ptb_test"] - 0.02)
    res["H2"] = bool(drop > res["random_drop_p95"]); res["PASS"] = res["H1"] and res["H2"]
    json.dump(res, open(OUT / "f7.json", "w"), indent=1, default=str)
    print("F7_RESULT " + json.dumps(res, default=str), flush=True); log("F7_DONE")


if __name__ == "__main__":
    main()
