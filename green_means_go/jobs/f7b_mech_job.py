# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["torch==2.5.1", "numpy<2", "pandas", "scipy", "wfdb", "huggingface_hub", "scikit-learn", "openpyxl", "neurokit2", "PyWavelets"]
# ///
"""F step 7b (HR subspace, random + matched-variance controls, Chapman check). F_STEP7_MECH_PREREG_2026-12-10: remove ECGFounder's heart-rate direction from the 1,024-d input of its linear `dense` head and test
whether athlete false alarms fall at matched screening-red sensitivity (vs 50 random directions). Cohorts, measurement (hr), forward pass,
splits, thresholds and bootstraps from f3_job.py (bucket copy). Prints F7_PROBE, F7_RESULT, F7_DONE."""
import json, os, sys
os.environ.setdefault("OUT", "/mnt/processed/athlete_ecg/f7b")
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
    chg = (D.source == "chapman").values & (D.group == "green").values & (hr < 50); ch_red = ((D.source == "chapman") & (D.group == "sr_red")).values
    sbr40 = ptb.values & (hr < 40)
    def ext(s, t): return {"chap_green_lt50": round(float((s[chg] > t).mean()), 4) if chg.any() else None, "chap_red_sens": round(float((s[ch_red] > t).mean()), 4),
                           "ptb_hr_lt40": round(float((s[sbr40] > t).mean()), 4) if sbr40.any() else None, "n_chap_green_lt50": int(chg.sum()), "n_ptb_lt40": int(sbr40.sum())}
    def proj(F, Vm): return F - (F @ Vm.T) @ Vm
    bins = np.digitize(hr[trm], [45, 50, 55, 60, 65, 70, 80, 90, 100]); means = np.stack([Fe[trm][bins == k].mean(0) for k in np.unique(bins) if (bins == k).sum() > 20])
    Vall = np.linalg.svd(means - means.mean(0), full_matrices=False)[2]
    base = evaluate(score(Fe)); s0 = score(Fe); base_ext = ext(s0, base["thr"])
    V = Vall[:3]; sV = score(proj(Fe, V)); abl = evaluate(sV); abl_ext = ext(sV, abl["thr"])
    diff = F3.paired_diff_boot(abl["flags"], base["flags"], cl); drop = base["afa"][0] - abl["afa"][0]
    rng = np.random.default_rng(1); r1, r2 = [], []
    Xc = Fe[trm] - Fe[trm].mean(0); P50 = np.linalg.svd(Xc[::max(1, len(Xc) // 4000)], full_matrices=False)[2][:50]
    for _ in range(100):
        Q = np.linalg.qr(rng.standard_normal((Fe.shape[1], 3)))[0].T; r1.append(base["afa"][0] - evaluate(score(proj(Fe, Q)))["afa"][0])
        Q2 = np.linalg.qr((rng.standard_normal((3, 50)) @ P50).T)[0].T; r2.append(base["afa"][0] - evaluate(score(proj(Fe, Q2)))["afa"][0])
    dims = {str(k): evaluate(score(proj(Fe, Vall[:k])))["afa"][0] for k in (1, 2, 3, 4, 5)}
    res = {"probe_r2": round(r2, 4) if False else None, "M0": {k: v for k, v in base.items() if k != "flags"}, "M0_ext": base_ext,
           "ablated": {k: v for k, v in abl.items() if k != "flags"}, "ablated_ext": abl_ext, "diff": diff, "drop": round(drop, 4),
           "rand_p95": round(float(np.percentile(r1, 95)), 4), "matched_p95": round(float(np.percentile(r2, 95)), 4),
           "rand_mean": round(float(np.mean(r1)), 4), "matched_mean": round(float(np.mean(r2)), 4), "dims_afa": dims}
    res["H1"] = bool(drop >= 0.15 and diff[1][1] < 0 and abl["sens_ptb_test"] >= base["sens_ptb_test"] - 0.02)
    res["H2"] = bool(drop > res["rand_p95"] and drop > res["matched_p95"])
    res["H3"] = bool(base_ext["chap_green_lt50"] is not None and base_ext["chap_green_lt50"] - abl_ext["chap_green_lt50"] >= 0.30)
    res["PASS"] = res["H1"] and res["H2"] and res["H3"]
    json.dump(res, open(OUT / "f7b.json", "w"), indent=1, default=str)
    print("F7B_RESULT " + json.dumps(res, default=str), flush=True); log("F7B_DONE")


if __name__ == "__main__":
    main()
