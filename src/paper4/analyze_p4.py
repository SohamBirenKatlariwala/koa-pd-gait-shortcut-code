"""Paper 4 (plan docs/analysis_plan_paper4.md v0.1-v0.2): shortcut / leakage audit of KOA-PD-NM.

Stage 1 (features): per pass -> walking segment, gait features G (near leg, mirrored to L->R, leg-length scaled),
                    nuisance features N, demographics A. Person-level = mean of passes.
Stage 2 (models):   RQ1 random pass-level vs person-grouped split (identical pipeline, pass level);
                    RQ2/RQ3 person-grouped stratified 5-fold CV x 20 seeds for majority / A / N / G / A+G;
                    RQ4 KOA severity (G vs age-only).
Outputs: results/paper4/<tag>/{passes.csv, persons.csv, rq1_leakage.csv, rq23_models.csv, rq23_paired.csv,
         rq4_severity.csv, confusion_*.csv}
Usage: python src/paper4/analyze_p4.py [--variant primary|native] [--model lr|rf] [--exclude-s2] [--seq01] [--koa-nm-50fps]
       python src/paper4/analyze_p4.py --features-only   (smoke test: no classifier)
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, medfilt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from angles import angle_at, fill_gaps, lowpass  # noqa: E402

DV = ROOT / "data" / "koa-pd-nm" / "KOA-PD-NM"
EXP = ROOT / "results" / "paper4" / "explore"
FS = 30.0                                  # nominal analysis rate (primary)
RNG = np.random.default_rng(20261110)
# MediaPipe indices; after mirroring all passes run left->right and the camera-side (near) leg is RIGHT
NEAR = dict(sh=12, hip=24, kn=26, an=28, wr=16)
LSH, RSH, LHIP, RHIP, LAN, RAN = 11, 12, 23, 24, 27, 28
OUT_AND_BACK = {"002_NM_02", "004_NM_02"}
S2_EXCLUDE = {"001_PD_02_SV"}             # helper walking beside the patient (+ long PD_SV clips, below)
NUIS = ["reencoded_30fps", "bitrate_mbps", "bytes", "duration_s", "first_det_s", "rec_day", "rec_hour", "bg_B", "bg_G",
        "bg_R", "bg_V", "bg_S", "bg_sharp", "body_h_px_median", "hip_y_px_median", "mid_red_frac", "dir_rl",
        "second_person_frac", "cloth_H", "cloth_S", "cloth_V"]
GAIT = ["cadence", "step_time", "step_cv", "step_asym", "speed_ll", "step_len_ll", "knee_rom", "knee_peak", "hip_rom",
        "trunk_lean"]
GAIT_EXPL = ["arm_swing"]
DEMO = ["age", "sex_m"]


# ------------------------------------------------------------------------------------------- stage 1: features
def walking_segment(img, width, rl, fs):
    """Boolean mask of the longest run moving in the pass direction (plan v0.1 rules). x already mirrored."""
    det = ~np.isnan(img[:, LHIP, 0])
    mx = (img[:, LHIP, 0] + img[:, RHIP, 0]) / 2
    inside = (mx > 0.05 * width) & (mx < 0.95 * width)
    x = fill_gaps(mx, int(round(0.1 * fs)))
    k = max(int(round(0.5 * fs)) // 2 * 2 + 1, 3)
    xs = medfilt(np.nan_to_num(x, nan=np.nanmedian(x) if np.isfinite(x).any() else 0.0), k)
    xs = lowpass(np.where(np.isfinite(x), xs, np.nan), fs=fs, fc=2.0)
    v = np.gradient(xs) * fs
    thr = 0.10 * np.nanmedian(np.abs(v[det & inside])) if (det & inside).any() else np.inf
    ok = det & inside & (np.nan_to_num(v) > thr)          # after mirroring, forward = +x
    best, cur, start, bstart = 0, 0, 0, 0
    for i, o in enumerate(ok):
        if o:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, bstart = cur, start
        else:
            cur = 0
    m = np.zeros(len(ok), bool); m[bstart:bstart + best] = True
    return m


def clothing_hsv(video, frame_idx, pts):
    """Mean HSV inside the near-leg bounding box (hip->ankle), on one mid-segment frame (nuisance feature)."""
    cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx)); ok, fr = cap.read(); cap.release()
    if not ok or not np.isfinite(pts).all():
        return (np.nan,) * 3
    x0, y0 = np.floor(pts.min(0)).astype(int); x1, y1 = np.ceil(pts.max(0)).astype(int)
    pad = max(int(0.15 * (y1 - y0)), 5)
    x0, x1 = max(x0 - pad, 0), min(x1 + pad, fr.shape[1]); y0, y1 = max(y0, 0), min(y1, fr.shape[0])
    if x1 <= x0 or y1 <= y0:
        return (np.nan,) * 3
    hsv = cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV).reshape(-1, 3).mean(0)
    return tuple(hsv)


def pass_features(npz, video, stem, variant):
    z = np.load(npz)
    img = z["img"].copy(); width = float(z["width"])
    fs = FS if variant == "primary" else float(z["fps_meta"])
    rl = stem.split("_")[2] == "02"
    vis = img[..., 3]
    img[vis < 0.5, :2] = np.nan                       # landmark visibility threshold
    if rl:
        img[..., 0] = width - img[..., 0]             # mirror: all passes left->right; near leg = RIGHT
    seg = walking_segment(img, width, rl, fs)
    out = dict(stem=stem, n_frames=len(img), seg_frames=int(seg.sum()), seg_s=seg.sum() / fs, fs=fs)
    if seg.sum() < 1.5 * fs:
        out["status"] = "segment_too_short"; return out
    P = img[seg, :, :2]
    gap = int(round(0.1 * fs))
    f = lambda a: lowpass(fill_gaps(a, gap), fs=fs, fc=6.0)
    key = [NEAR["hip"], NEAR["kn"], NEAR["an"]]
    valid = np.isfinite(P[:, key, 0]).all(1).mean()
    out["valid_frac"] = valid
    if valid < 0.8:
        out["status"] = "low_valid"; return out
    leg = np.nanmedian(np.linalg.norm(P[:, NEAR["hip"]] - P[:, NEAR["an"]], axis=1))
    out["leg_px"] = leg
    sep = f(np.abs(P[:, LAN, 0] - P[:, RAN, 0]) / leg)        # label-free step signal
    pk, _ = find_peaks(np.nan_to_num(sep), distance=max(int(0.25 * fs), 1), prominence=0.1)
    out["n_steps"] = len(pk)
    if len(pk) < 4:
        out["status"] = "too_few_steps"; return out
    st = np.diff(pk) / fs
    out.update(step_time=st.mean(), cadence=60.0 / st.mean(), step_cv=st.std(ddof=1) / st.mean(),
               step_asym=abs(st[0::2].mean() - st[1::2].mean()) / st.mean())
    mx = f((P[:, LHIP, 0] + P[:, RHIP, 0]) / 2)
    t = np.arange(len(mx)) / fs; m = np.isfinite(mx)
    out["speed_ll"] = np.polyfit(t[m], mx[m], 1)[0] / leg
    out["step_len_ll"] = out["speed_ll"] * out["step_time"]
    knee = f(180 - angle_at(P[:, NEAR["hip"]], P[:, NEAR["kn"]], P[:, NEAR["an"]]))
    hip = f(180 - angle_at(P[:, NEAR["sh"]], P[:, NEAR["hip"]], P[:, NEAR["kn"]]))
    out.update(knee_rom=np.nanpercentile(knee, 95) - np.nanpercentile(knee, 5), knee_peak=np.nanpercentile(knee, 95),
               hip_rom=np.nanpercentile(hip, 95) - np.nanpercentile(hip, 5))
    trunk = ((P[:, LSH] + P[:, RSH]) / 2) - ((P[:, LHIP] + P[:, RHIP]) / 2)
    out["trunk_lean"] = np.nanmean(np.degrees(np.arctan2(trunk[:, 0], -trunk[:, 1])))   # + = forward (toward +x)
    wr = f(P[:, NEAR["wr"], 0] - P[:, NEAR["hip"], 0]) / leg
    out["arm_swing"] = np.nanpercentile(wr, 95) - np.nanpercentile(wr, 5)
    # nuisance: clothing colour at mid-segment frame (unmirrored pixel coordinates)
    mid = np.where(seg)[0][len(np.where(seg)[0]) // 2]
    raw = np.load(npz)["img"][mid, [NEAR["hip"], NEAR["kn"], NEAR["an"]] if not rl else [LHIP, 25, LAN], :2]
    vid_frame = mid if variant == "native" or str(z["keep"]) == "" else int(round(np.load(npz)["t_true"][mid] * float(z["fps_container"])))
    out["cloth_H"], out["cloth_S"], out["cloth_V"] = clothing_hsv(video, vid_frame, raw)
    out["status"] = "ok"
    return out


def build(variant):
    inv = pd.read_csv(EXP / "nuisance_by_clip.csv")
    inv = inv[inv.bytes > 0].copy()
    inv["stem"] = inv.file.str.replace(".MOV", "", regex=False)
    rows = []
    for r in inv.itertuples():
        video = DV / ("NM" if r.cls == "NM" else f"{r.cls}/{r.folder}") / r.file
        npz = (ROOT / "results" / "paper4" / "rtmpose" / "KOA-PD-NM" if EST == "rtmpose" else ROOT / "results" / "paper4" / "mediapipe" / variant) / video.parent.relative_to(DV) / f"{r.stem}.npz"
        if variant == "native" and not npz.exists():          # 30 fps clips have no native variant -> use primary
            npz = ROOT / "results" / "paper4" / "mediapipe" / "primary" / video.parent.relative_to(DV) / f"{r.stem}.npz"
        if not npz.exists():
            rows.append(dict(stem=r.stem, status="no_mediapipe")); continue
        rows.append(pass_features(npz, video, r.stem, variant))
    feat = pd.DataFrame(rows)
    p = inv.merge(feat, on="stem", how="left")
    # second-person flag from the num_poses=2 run
    sp = []
    for r in p.itertuples():
        f2 = next((ROOT / "results/paper4/mediapipe/np2").rglob(f"{r.stem}.npz"), None)
        sp.append(float((np.load(f2)["n_poses"] > 1).mean()) if f2 is not None else np.nan)
    p["second_person_frac"] = sp
    p["rec_day"] = (pd.to_datetime(p.rec_date) - pd.Timestamp("2019-06-01")).dt.days
    p["dir_rl"] = (p.seq == 2).astype(float)
    p["reencoded_30fps"] = p.reencoded_30fps.astype(float)
    demo = pd.read_csv(EXP / "demographics.csv")
    demo["sex_m"] = (demo.sex.str.lower().str.startswith("m")).astype(float)
    p = p.merge(demo[["person_key", "age", "sex_m", "height_m"]], on="person_key", how="left")
    return p


# ------------------------------------------------------------------------------------------- stage 2: models
def model(kind, seed):
    """Median imputation and scaling are fitted inside each training fold (never on test data)."""
    if kind == "rf":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=seed))
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))


def boot_ba(y, yhat, nboot=10_000):
    y, yhat = np.asarray(y), np.asarray(yhat); n = len(y)
    idx = RNG.integers(0, n, size=(nboot, n))
    vals = [balanced_accuracy_score(y[i], yhat[i]) for i in idx]
    return np.nanpercentile(vals, [2.5, 97.5])


def grouped_cv_predict(X, y, kind, seeds=20):
    """Person-level stratified 5-fold CV (one row per person = grouped), repeated over seeds; majority vote of seeds."""
    y = np.asarray(y)
    preds = np.empty((seeds, len(y)), dtype=y.dtype); bas = []
    Xs = X if X is not None else np.zeros((len(y), 1))      # majority baseline uses no features
    for s in range(seeds):
        skf = StratifiedKFold(5, shuffle=True, random_state=s)
        yh = np.empty(len(y), dtype=y.dtype)
        for tr, te in skf.split(Xs, y):
            m = DummyClassifier(strategy="most_frequent") if kind == "majority" else model(kind, s)
            m.fit(Xs[tr], y[tr])
            yh[te] = m.predict(Xs[te])
        preds[s] = yh; bas.append(balanced_accuracy_score(y, yh))
    vote = np.array([pd.Series(preds[:, i]).mode().iloc[0] for i in range(len(y))], dtype=y.dtype)
    return vote, np.array(bas)


def run_models(persons, kind, tag_out):
    y = persons["cls"].values
    sets = {"majority": None, "A_age_sex": DEMO, "N_nuisance": NUIS, "G_gait": GAIT, "AG_age_sex_gait": DEMO + GAIT}
    res, oof = [], {}
    for name, cols in sets.items():
        X = None if cols is None else persons[cols].astype(float).values   # NaNs imputed fold-wise in the pipeline
        vote, bas = grouped_cv_predict(X, y, "majority" if cols is None else kind)
        lo, hi = boot_ba(y, vote)
        res.append(dict(model=name, n_persons=len(y), ba_vote=balanced_accuracy_score(y, vote), ba_lo=lo, ba_hi=hi,
                        ba_seed_mean=bas.mean(), ba_seed_min=bas.min(), ba_seed_max=bas.max(),
                        macro_f1=f1_score(y, vote, average="macro")))
        oof[name] = vote
        cm = pd.DataFrame(confusion_matrix(y, vote, labels=["KOA", "PD", "NM"]), index=["KOA", "PD", "NM"], columns=["KOA", "PD", "NM"])
        cm.to_csv(tag_out / f"confusion_{name}.csv")
    paired = []
    for a, b in [("G_gait", "N_nuisance"), ("G_gait", "A_age_sex"), ("AG_age_sex_gait", "A_age_sex"), ("G_gait", "majority")]:
        n = len(y); idx = RNG.integers(0, n, size=(10_000, n))
        d = [balanced_accuracy_score(y[i], oof[a][i]) - balanced_accuracy_score(y[i], oof[b][i]) for i in idx]
        paired.append(dict(comparison=f"{a} - {b}", diff=balanced_accuracy_score(y, oof[a]) - balanced_accuracy_score(y, oof[b]),
                           lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
    return pd.DataFrame(res), pd.DataFrame(paired)


def rq1_leakage(passes, kind, seeds=20):
    d = passes.dropna(subset=GAIT).reset_index(drop=True)
    X = d[GAIT].astype(float).values; y = d.cls.values; g = d.person_key.values
    rows = []
    for split in ("random_pass", "grouped_person"):
        bas = []
        for s in range(seeds):
            if split == "random_pass":
                tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=s, stratify=y)
            else:
                tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=s).split(X, y, g))
            m = model(kind, s).fit(X[tr], y[tr]); bas.append(balanced_accuracy_score(y[te], m.predict(X[te])))
        bas = np.array(bas)
        rows.append(dict(split=split, features="G_gait", n_passes=len(y), ba_mean=bas.mean(), ba_sd=bas.std(ddof=1),
                         ba_min=bas.min(), ba_max=bas.max()))
    return pd.DataFrame(rows)


def rq4_severity(persons, kind):
    k = persons[persons.cls == "KOA"].copy()
    order = {"EL": 0, "MD": 1, "SV": 2}; y = k.severity.map(order).values
    rows = []
    for name, cols in [("majority", None), ("age_only", ["age"]), ("G_gait", GAIT)]:
        X = None if cols is None else k[cols].astype(float).values         # NaNs imputed fold-wise in the pipeline
        vote, bas = grouped_cv_predict(X, y.astype(int), "majority" if cols is None else kind)
        vote = vote.astype(int)
        rows.append(dict(model=name, n=len(y), ba=balanced_accuracy_score(y, vote), mae_levels=np.abs(vote - y).mean(),
                         qw_kappa=cohen_kappa_score(y, vote, weights="quadratic")))
    return pd.DataFrame(rows)


EST = os.environ.get("P4_EST", "mediapipe")   # "rtmpose" = second-estimator check (docs/second_estimator_plan.md, amendment 2026-12-09)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="primary", choices=["primary", "native"])
    ap.add_argument("--model", default="lr", choices=["lr", "rf"])
    ap.add_argument("--exclude-s2", action="store_true"); ap.add_argument("--seq01", action="store_true")
    ap.add_argument("--koa-nm-50fps", action="store_true"); ap.add_argument("--features-only", action="store_true")
    a = ap.parse_args()
    tag = f"{a.variant}_{a.model}" + ("_exS2" if a.exclude_s2 else "") + ("_seq01" if a.seq01 else "") + ("_koanm50" if a.koa_nm_50fps else "") + ("_rtmpose" if EST == "rtmpose" else "")
    out = ROOT / "results" / "paper4" / tag; out.mkdir(parents=True, exist_ok=True)
    feats_csv = ROOT / "results" / "paper4" / f"passes_{a.variant}{'_rtmpose' if EST == 'rtmpose' else ''}.csv"
    if feats_csv.exists():
        p = pd.read_csv(feats_csv)
    else:
        p = build(a.variant); p.to_csv(feats_csv, index=False)
    if a.features_only:
        print(p.status.value_counts().to_dict()); sys.exit(0)
    q = p[p.status == "ok"].copy()   # out-and-back clips: the segment rule keeps only the labelled direction
    if a.exclude_s2:
        q = q[~q.stem.isin(S2_EXCLUDE) & ~((q.group == "PD_SV") & (q.duration_s > 100))]
    if a.seq01:
        q = q[q.seq == 1]
    if a.koa_nm_50fps:
        q = q[q.cls.isin(["KOA", "NM"]) & (q.reencoded_30fps == 0)]
    q.to_csv(out / "passes.csv", index=False)
    persons = q.groupby("person_key").agg({**{c: "mean" for c in GAIT + GAIT_EXPL + NUIS + DEMO}, "cls": "first",
                                           "severity": "first", "group": "first"}).reset_index()
    persons.to_csv(out / "persons.csv", index=False)
    rq1_leakage(q, a.model).to_csv(out / "rq1_leakage.csv", index=False)
    r, pr = run_models(persons, a.model, out); r.to_csv(out / "rq23_models.csv", index=False); pr.to_csv(out / "rq23_paired.csv", index=False)
    if not a.koa_nm_50fps:
        rq4_severity(persons, a.model).to_csv(out / "rq4_severity.csv", index=False)
    print(f"{tag}: passes {len(q)}, persons {len(persons)}, by class {persons.cls.value_counts().to_dict()}")
