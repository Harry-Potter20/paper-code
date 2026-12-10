# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["torch==2.5.1", "numpy<2", "pandas", "scipy", "wfdb", "huggingface_hub", "scikit-learn", "openpyxl", "neurokit2", "PyWavelets",
#                 "hydra-core", "omegaconf", "cython", "bitarray", "sacrebleu", "regex", "tqdm", "einops", "timm", "transformers==4.46.3", "soundfile"]
# ///
"""F_STEP5_PREREG_2026-12-09: replicate step 3b's criteria-labelled readout on ECG-FM (wanglab/ecg-fm, MIT).
Cohorts, preprocessing, SR-red definition, splits, readout trainer and bootstraps are IMPORTED from step 3's f3_job.py (bucket copy at
/mnt/code/athlete_ecg/f3_job.py, identical to the committed one), so they are byte-identical to steps 1-3b.
Writes /mnt/processed/athlete_ecg/f5/{f5.json, per_ecg_5.csv}; prints F5_RESULT <json>, F5_DONE."""
import json, os, subprocess, sys, time
os.environ.setdefault("OUT", "/mnt/processed/athlete_ecg/f5")
sys.path.insert(0, "/mnt/code/athlete_ecg")
import numpy as np, pandas as pd, torch
import urllib.request as _ur                                      # network hardening only (PhysioNet 502s on 2026-12-09); data unchanged
_PN, _S3 = "https://physionet.org/files/", "https://physionet-open.s3.amazonaws.com/"
def _retry(fn):
    def w(url, *a, **k):
        last = None
        for i in range(6):
            for u in ([url, url.replace(_PN, _S3)] if isinstance(url, str) and url.startswith(_PN) else [url]):
                try: return fn(u, *a, **k)
                except Exception as e: last = e
            time.sleep(5 * (i + 1))
        raise last
    return w
_ur.urlopen, _ur.urlretrieve = _retry(_ur.urlopen), _retry(_ur.urlretrieve)
from multiprocessing import Pool
import f3_job as F3
from huggingface_hub import hf_hub_download
log, OUT, DEV = F3.log, F3.OUT, F3.DEV
EXCL = {"Poor data quality", "Sinus rhythm"}                       # excluded from M0-FM (prereg)
AGG = {"Poor data quality": "max", "Sinus rhythm": "mean", "Premature ventricular contraction": "max", "Tachycardia": "mean",
       "Ventricular tachycardia": "max", "Supraventricular tachycardia with aberrancy": "max", "Bradycardia": "mean", "Infarction": "mean",
       "Atrioventricular block": "mean", "Right bundle branch block": "mean", "Left bundle branch block": "mean", "Electronic pacemaker": "max",
       "Atrial fibrillation": "mean", "Atrial flutter": "mean", "Accessory pathway conduction": "mean", "1st degree atrioventricular block": "mean",
       "Bifascicular block": "mean"}                                 # ECG-FM quickstart's per-label aggregation
LABELS = ["Poor data quality", "Sinus rhythm", "Premature ventricular contraction", "Tachycardia", "Ventricular tachycardia",
          "Supraventricular tachycardia with aberrancy", "Atrial fibrillation", "Atrial flutter", "Bradycardia", "Accessory pathway conduction",
          "Atrioventricular block", "1st degree atrioventricular block", "Bifascicular block", "Right bundle branch block",
          "Left bundle branch block", "Infarction", "Electronic pacemaker"]   # label_def.csv order (logit order)


def load_ecgfm():
    if not os.path.isdir("/tmp/fs"):
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/Jwoo5/fairseq-signals", "/tmp/fs"], check=True)
    sys.path.insert(0, "/tmp/fs")
    from fairseq_signals.models import build_model_from_checkpoint
    ck = hf_hub_download("wanglab/ecg-fm", "mimic_iv_ecg_finetuned.pt"); hf_hub_download("wanglab/ecg-fm", "mimic_iv_ecg_finetuned.yaml")
    return build_model_from_checkpoint(checkpoint_path=ck).eval().to(DEV)


@torch.no_grad()
def ecgfm_forward(m, X, bs=64):
    """X: list of (12, 5000) arrays (steps 1-3b preprocessing). Per-lead z-score, two 5-s segments, ECG-FM pooling; -> (N,17) probs, (N,768) emb."""
    P, E = [], []
    for i in range(0, len(X), bs):
        x = np.stack(X[i:i + bs]).astype(np.float32)
        x = (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-8)
        seg = torch.from_numpy(np.concatenate([x[:, :, :2500], x[:, :, 2500:5000]])).to(DEV)      # [2B, 12, 2500]: first halves, then second halves
        o = m(source=seg); p = torch.sigmoid(o["out"]).float().cpu().numpy(); enc = o["encoder_out"]
        e = torch.div(enc.sum(1), (enc != 0).sum(1)).float().cpu().numpy(); B = len(x)
        p1, p2 = p[:B], p[B:]
        P.append(np.stack([np.maximum(p1[:, j], p2[:, j]) if AGG[l] == "max" else (p1[:, j] + p2[:, j]) / 2 for j, l in enumerate(LABELS)], 1))
        E.append((e[:B] + e[B:]) / 2)
        if (i // bs) % 40 == 0: log(f"PROGRESS ecgfm {i + B}/{len(X)}")
    return np.concatenate(P), np.concatenate(E)


def referrals(afa, sens, ps=(0.005, 0.01, 0.02)):
    return {f"p={p}": {"referrals_per_1000": round(1000 * ((1 - p) * afa + p * sens), 1), "missed_per_1000": round(1000 * p * (1 - sens), 2)} for p in ps}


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
    log("PHASE_START ecgfm forward"); m = load_ecgfm(); P, E = ecgfm_forward(m, X); del m; torch.cuda.empty_cache()
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ptb = D.source == "ptbxl"; lab_ok = D.group.isin(["sr_red", "normal", "green"]); yc = (D.group == "sr_red").astype(int).values
    tr = (ptb & D.fold.between(1, 6) & lab_ok).values; va = (ptb & (D.fold == 7) & lab_ok).values
    thr_mask = (ptb & (D.fold == 8) & (D.group == "sr_red")).values
    fin = [j for j, l in enumerate(LABELS) if l not in EXCL]
    S = {"M0_fm": P[:, fin].max(1)}
    for sd in (0, 1, 2):
        log(f"PHASE_START M3-FM seed {sd}"); S[f"M3_fm_s{sd}"], _ = F3.train_head(E, yc, tr, va, seed=sd)
    S["linear_fm"] = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=4000)).fit(E[tr | va], yc[tr | va]).predict_proba(E)[:, 1]
    test_ptb = ptb & D.fold.isin([9, 10]); ch = D.source == "chapman"
    nor_n = (D.source == "norwegian") & (D.group == "normal"); pf = D.source == "pf12red"; ath = nor_n | pf; cl = D.cluster[ath].tolist()
    rate = lambda s, t, msk: round(float((s[msk.values if hasattr(msk, "values") else msk] > t).mean()), 4)
    res = {"n": {"fold8_sr_red": int(thr_mask.sum()), "test_ptb_sr_red": int((test_ptb & (D.group == "sr_red")).sum()), "athletes": int(ath.sum())}, "methods": {}}
    for name, s in S.items():
        res["methods"][name] = {}
        for tg in (0.90, 0.95):
            t = float(np.quantile(s[thr_mask], 1 - tg))
            r = {"thr": round(t, 5), "sens_fold8": rate(s, t, thr_mask), "sens_ptb_test": rate(s, t, test_ptb & (D.group == "sr_red")),
                 "sens_chapman": rate(s, t, ch & (D.group == "sr_red")), "fa_green_ptb_test": rate(s, t, test_ptb & (D.group == "green")),
                 "fa_normal_ptb_test": rate(s, t, test_ptb & (D.group == "normal")), "fa_green_chapman": rate(s, t, ch & (D.group == "green")),
                 "fa_normal_chapman": rate(s, t, ch & (D.group == "normal")),
                 "afa_norwegian": F3.cluster_boot((s[nor_n.values] > t).astype(float), D.cluster[nor_n].tolist()),
                 "afa_pf12red": F3.cluster_boot((s[pf.values] > t).astype(float), D.cluster[pf].tolist()),
                 "afa_pooled": F3.cluster_boot((s[ath.values] > t).astype(float), cl)}
            res["methods"][name][str(tg)] = r
            log(f"METHOD {name} @{tg}: sens ptb {r['sens_ptb_test']} ch {r['sens_chapman']} | AFA {r['afa_pooled']} | green ptb {r['fa_green_ptb_test']}")
    m0 = res["methods"]["M0_fm"]["0.9"]; f0 = (S["M0_fm"][ath.values] > m0["thr"]).astype(float); res["F5_H1"] = {}
    for sd in (0, 1, 2):
        k = f"M3_fm_s{sd}"; r = res["methods"][k]["0.9"]; f3 = (S[k][ath.values] > r["thr"]).astype(float); d = F3.paired_diff_boot(f3, f0, cl)
        res["F5_H1"][k] = {"afa_m3": r["afa_pooled"][0], "afa_m0": m0["afa_pooled"][0], "diff": d, "sens_m3": r["sens_ptb_test"], "sens_m0": m0["sens_ptb_test"],
                           "chapman_sens_m3": r["sens_chapman"],
                           "PASS": bool(r["afa_pooled"][0] <= 0.5 * m0["afa_pooled"][0] and d[1][1] < 0 and r["sens_ptb_test"] >= m0["sens_ptb_test"] - 0.02 and r["sens_chapman"] >= 0.80)}
    res["PRIMARY_PASS"] = res["F5_H1"]["M3_fm_s0"]["PASS"]; res["ROBUST_ALL_SEEDS"] = all(v["PASS"] for v in res["F5_H1"].values())
    # secondary: clinical units for both models (ECGFounder numbers from step 3b's saved result)
    ref = {"ecgfm_M0": referrals(m0["afa_pooled"][0], m0["sens_ptb_test"]),
           "ecgfm_M3_s0": referrals(res["methods"]["M3_fm_s0"]["0.9"]["afa_pooled"][0], res["methods"]["M3_fm_s0"]["0.9"]["sens_ptb_test"])}
    try:
        f3b = json.load(open("/mnt/processed/athlete_ecg/f3b/f3b.json"))["methods"]
        for k, v in (("ecgfounder_M0", "M0_model"), ("ecgfounder_M3_s0", "M3_mlp_s0")):
            ref[k] = referrals(f3b[v]["0.9"]["afa_pooled"][0], f3b[v]["0.9"]["sens_ptb_test"])
    except Exception as e:
        ref["ecgfounder_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    res["referrals"] = ref
    # secondary: cross-model agreement on athlete flags (only if row order matches step 3b's saved table)
    try:
        p3 = pd.read_csv("/mnt/processed/athlete_ecg/f3b/per_ecg_3b.csv")
        same = len(p3) == len(D) and (p3.source.values == D.source.values).all() and (p3.group.values == D.group.values).all()
        if same:
            f3b = json.load(open("/mnt/processed/athlete_ecg/f3b/f3b.json"))["methods"]; a = ath.values
            fl = lambda s, t: (s[a] > t)
            g0 = fl(p3.M0_model.values, f3b["M0_model"]["0.9"]["thr"]); h0 = fl(S["M0_fm"], m0["thr"])
            g3 = fl(p3.M3_mlp_s0.values, f3b["M3_mlp_s0"]["0.9"]["thr"]); h3 = fl(S["M3_fm_s0"], res["methods"]["M3_fm_s0"]["0.9"]["thr"])
            j = lambda x, y: round(float((x & y).sum() / max(1, (x | y).sum())), 3)
            res["agreement_athletes"] = {"M0_jaccard": j(g0, h0), "M3_jaccard": j(g3, h3), "n": int(a.sum())}
        else:
            res["agreement_athletes"] = "not computed: row order differs from step 3b"
    except Exception as e:
        res["agreement_athletes"] = f"not computed: {type(e).__name__}"
    pd.concat([D.drop(columns=["path"]), pd.DataFrame(S)], axis=1).to_csv(OUT / "per_ecg_5.csv", index=False)
    json.dump(res, open(OUT / "f5.json", "w"), indent=1, default=str)
    log("F5_H1 " + json.dumps(res["F5_H1"]) + f" | PRIMARY_PASS {res['PRIMARY_PASS']} ROBUST {res['ROBUST_ALL_SEEDS']}")
    print("F5_RESULT " + json.dumps(res, default=str), flush=True); log("F5_DONE")


if __name__ == "__main__":
    main()
