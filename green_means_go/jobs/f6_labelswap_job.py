# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["torch==2.5.1", "numpy<2", "pandas", "scipy", "wfdb", "huggingface_hub", "scikit-learn", "openpyxl", "neurokit2", "PyWavelets",
#                 "hydra-core", "omegaconf", "cython", "bitarray", "sacrebleu", "regex", "tqdm", "einops", "timm", "transformers==4.46.3", "soundfile"]
# ///
"""F_STEP6_PREREG_2026-12-10: label-swap control. For ECGFounder and ECG-FM, train M3 (criteria labels: green = negative) and M3-GP
(general-population labels: green = positive) on IDENTICAL training ECGs, splits, MLP, seeds and fold-8 thresholds; compare athlete
false alarms at matched 90% screening-red sensitivity. Cohorts/preprocessing/train_head/bootstraps imported from f3_job.py; ECG-FM
loading/forward imported from f5_ecgfm_job.py (bucket copies at /mnt/code/athlete_ecg). Prints F6_RESULT <json>, F6_DONE."""
import json, os, sys
os.environ.setdefault("OUT", "/mnt/processed/athlete_ecg/f6")
sys.path.insert(0, "/mnt/code/athlete_ecg")
import numpy as np, pandas as pd, torch
from multiprocessing import Pool
import f5_ecgfm_job as F5                      # also applies the PhysioNet retry/S3 fallback; imports f3_job as F5.F3
F3 = F5.F3; log, OUT = F3.log, F3.OUT
os.makedirs(OUT, exist_ok=True)


def main():
    log("PHASE_START cohorts (imported f3 pipeline)")
    items = F3.ptbxl_items() + F3.chapman_items(); nor, _ = F3.norwegian_items(); items += nor
    X, meta = [], []
    with Pool(F3.NPROC) as pool:
        for k, r in enumerate(pool.imap(F3.load_item, items, chunksize=8)):
            if r is not None: X.append(r[0]); meta.append(r[2])
            if (k + 1) % 2000 == 0: log(f"PROGRESS load {k + 1}/{len(items)}")
    pX, _, pmeta, _ = F3.pf12red(); X += pX; meta += pmeta
    D = pd.DataFrame(meta, columns=["source", "group", "path", "fold", "sex", "cluster", "cohort"])
    log("loaded: " + json.dumps({f"{a}/{b}": int(v) for (a, b), v in D.groupby(["source", "group"]).size().items()}))
    feats = {}
    log("PHASE_START ecgfounder forward"); m, labels = F3.load_model(); P0, Fe, H = F3.forward_all(m, X); del m, H; torch.cuda.empty_cache()
    feats["ecgfounder"] = (Fe, P0[:, {l: i for i, l in enumerate(labels)}["ABNORMAL ECG"]])
    log("PHASE_START ecgfm forward"); m = F5.load_ecgfm(); P1, E = F5.ecgfm_forward(m, X); del m; torch.cuda.empty_cache()
    fin = [j for j, l in enumerate(F5.LABELS) if l not in F5.EXCL]; feats["ecgfm"] = (E, P1[:, fin].max(1))
    ptb = D.source == "ptbxl"; lab_ok = D.group.isin(["sr_red", "normal", "green"])
    tr = (ptb & D.fold.between(1, 6) & lab_ok).values; va = (ptb & (D.fold == 7) & lab_ok).values
    thr_mask = (ptb & (D.fold == 8) & (D.group == "sr_red")).values
    y_crit = (D.group == "sr_red").astype(int).values                       # M3: green = negative
    y_gp = D.group.isin(["sr_red", "green"]).astype(int).values             # M3-GP: green = positive (general-population convention)
    test_ptb = ptb & D.fold.isin([9, 10]); ch = D.source == "chapman"
    nor_n = (D.source == "norwegian") & (D.group == "normal"); pf = D.source == "pf12red"; ath = nor_n | pf; cl = D.cluster[ath].tolist()
    rate = lambda s, t, msk: round(float((s[msk.values if hasattr(msk, "values") else msk] > t).mean()), 4)
    res = {"n": {"fold8_sr_red": int(thr_mask.sum()), "athletes": int(ath.sum()), "train": int(tr.sum()),
                 "train_green": int((tr & (D.group == "green").values).sum())}, "models": {}}
    per = {}
    for mod, (F, m0) in feats.items():
        S = {"M0": m0}
        for sd in (0, 1, 2):
            log(f"PHASE_START {mod} M3 seed {sd}"); S[f"M3_s{sd}"], _ = F3.train_head(F, y_crit, tr, va, seed=sd)
            log(f"PHASE_START {mod} M3GP seed {sd}"); S[f"M3GP_s{sd}"], _ = F3.train_head(F, y_gp, tr, va, seed=sd)
        R = {"methods": {}, "H1": {}}
        for name, s in S.items():
            t = float(np.quantile(s[thr_mask], 1 - 0.90))
            R["methods"][name] = {"thr": round(t, 5), "sens_fold8": rate(s, t, thr_mask), "sens_ptb_test": rate(s, t, test_ptb & (D.group == "sr_red")),
                                  "sens_chapman": rate(s, t, ch & (D.group == "sr_red")), "fa_green_ptb_test": rate(s, t, test_ptb & (D.group == "green")),
                                  "fa_normal_ptb_test": rate(s, t, test_ptb & (D.group == "normal")),
                                  "afa_norwegian": F3.cluster_boot((s[nor_n.values] > t).astype(float), D.cluster[nor_n].tolist()),
                                  "afa_pf12red": F3.cluster_boot((s[pf.values] > t).astype(float), D.cluster[pf].tolist()),
                                  "afa_pooled": F3.cluster_boot((s[ath.values] > t).astype(float), cl)}
            per[f"{mod}_{name}"] = s
            log(f"{mod} {name}: sens ptb {R['methods'][name]['sens_ptb_test']} | AFA {R['methods'][name]['afa_pooled']}")
        fl = lambda k: (S[k][ath.values] > R["methods"][k]["thr"]).astype(float)
        for sd in (0, 1, 2):
            a, b = f"M3GP_s{sd}", f"M3_s{sd}"; d = F3.paired_diff_boot(fl(a), fl(b), cl)
            R["H1"][f"seed{sd}"] = {"afa_gp": R["methods"][a]["afa_pooled"][0], "afa_crit": R["methods"][b]["afa_pooled"][0], "diff_gp_minus_crit": d,
                                    "gp_vs_m0": F3.paired_diff_boot(fl(a), fl("M0"), cl), "PASS": bool(d[0] >= 0.15 and d[1][0] > 0)}
        R["PRIMARY_PASS"] = R["H1"]["seed0"]["PASS"]; R["ROBUST_ALL_SEEDS"] = all(v["PASS"] for v in R["H1"].values())
        res["models"][mod] = R
        log(f"F6_H1 {mod} " + json.dumps(R["H1"]) + f" | PRIMARY {R['PRIMARY_PASS']} ROBUST {R['ROBUST_ALL_SEEDS']}")
    res["F6_PASS_BOTH"] = all(res["models"][k]["PRIMARY_PASS"] for k in res["models"])
    pd.concat([D.drop(columns=["path"]), pd.DataFrame(per)], axis=1).to_csv(OUT / "per_ecg_6.csv", index=False)
    json.dump(res, open(OUT / "f6.json", "w"), indent=1, default=str)
    print("F6_RESULT " + json.dumps(res, default=str), flush=True); log("F6_DONE")


if __name__ == "__main__":
    main()
