"""Paper 4, exploratory analysis 4A (added 2026-11-17 after internal review; plan v0.5).

Can diagnosis be classified from the background scene alone, with no person in the image?
Input: per-clip temporal-median background images (54 x 96 RGB) from the acquisition audit
(results/paper4/explore/scene_bg.npz; the moving person is removed by the temporal median).
Variants:
  bg_full  - whole median background image
  bg_band  - rows that ANY person occupies in ANY clip are removed (one fixed mask for all clips,
             derived from hip height and body height in scene.csv), leaving only scenery above and
             below the walking band; this guards against residual ghosting of slow walkers.
Pixels are averaged over a person's two passes. Model: in-fold standardisation -> PCA (20 components)
-> L2 logistic regression (C=1, balanced). Person-level stratified 5-fold CV x 20 seeds, majority vote,
person bootstrap CI (10,000), identical to the primary pipeline. Persons = the 89 analysed persons.
Output: results/paper4/background_classifier/{models,paired}.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
EX = ROOT / "results" / "paper4" / "explore"
OUT = ROOT / "results" / "paper4" / "background_classifier"; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261117)


def person_key(clip):
    p = clip.split("_")              # 001_KOA_01_EL | 001_NM_01 | 001_PD_01_MD
    cls = p[1]; sev = p[3] if len(p) > 3 else "NA"
    return f"{cls}_{sev}_{p[0]}"


bg = np.load(EX / "scene_bg.npz")
scene = pd.read_csv(EX / "scene.csv")
scene["clip"] = scene.file.str.replace(".MOV", "", regex=False)
# fixed band mask (rows in the 54-row image) covering every person in every clip
H_FULL = 1080.0
top = (scene.hip_y_px_median - 0.6 * scene.body_h_px_median).min()
bot = (scene.hip_y_px_median + 0.6 * scene.body_h_px_median).max()
r0, r1 = int(np.floor(top / H_FULL * 54)), int(np.ceil(bot / H_FULL * 54))
keep_rows = [r for r in range(54) if r < r0 or r > r1]
print(f"band removed: rows {r0}-{r1} of 54; rows kept: {len(keep_rows)}")

persons = pd.read_csv(ROOT / "results" / "paper4" / "primary_lr" / "persons.csv")[["person_key", "cls"]]
imgs = {}
for k in bg.files:
    imgs.setdefault(person_key(k), []).append(bg[k].astype(float) / 255.0)
persons = persons[persons.person_key.isin(imgs)].reset_index(drop=True)
y = persons.cls.values
X_full = np.stack([np.mean(imgs[p], axis=0).reshape(-1) for p in persons.person_key])
X_band = np.stack([np.mean(imgs[p], axis=0)[keep_rows].reshape(-1) for p in persons.person_key])


def cv_vote(X, seeds=20):
    preds = np.empty((seeds, len(y)), dtype=object); bas = []
    for s in range(seeds):
        yh = np.empty(len(y), dtype=object)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
            m = make_pipeline(StandardScaler(), PCA(n_components=20, random_state=s),
                              LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
            m.fit(X[tr], y[tr]); yh[te] = m.predict(X[te])
        preds[s] = yh; bas.append(balanced_accuracy_score(y, yh.astype(str)))
    vote = np.array([pd.Series(preds[:, i]).mode().iloc[0] for i in range(len(y))]).astype(str)
    return vote, np.array(bas)


def boot(a, b=None, n=10_000):
    idx = rng.integers(0, len(y), size=(n, len(y)))
    if b is None:
        v = [balanced_accuracy_score(y[i], a[i]) for i in idx]
    else:
        v = [balanced_accuracy_score(y[i], a[i]) - balanced_accuracy_score(y[i], b[i]) for i in idx]
    return np.percentile(v, [2.5, 97.5])


rows, votes = [], {}
for name, X in [("bg_full", X_full), ("bg_band", X_band)]:
    vote, bas = cv_vote(X); votes[name] = vote
    lo, hi = boot(vote)
    rows.append(dict(features=name, n_persons=len(y), n_pixels=X.shape[1], ba=balanced_accuracy_score(y, vote),
                     lo=lo, hi=hi, seed_min=bas.min(), seed_max=bas.max()))
    pd.DataFrame(confusion_matrix(y, vote, labels=["KOA", "PD", "NM"]), index=["KOA", "PD", "NM"],
                 columns=["KOA", "PD", "NM"]).to_csv(OUT / f"confusion_{name}.csv")
# paired vs gait (primary logistic-regression out-of-fold votes are recomputed identically here)
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
import analyze_p4 as A  # noqa: E402
P = pd.read_csv(ROOT / "results" / "paper4" / "primary_lr" / "persons.csv")
P = P.set_index("person_key").loc[persons.person_key].reset_index()
gvote, _ = A.grouped_cv_predict(P[A.GAIT].astype(float).values, P.cls.values, "lr")
gvote = gvote.astype(str)
paired = []
for name in votes:
    lo, hi = boot(votes[name], gvote)
    paired.append(dict(comparison=f"{name} - gait", diff=balanced_accuracy_score(y, votes[name]) - balanced_accuracy_score(y, gvote), lo=lo, hi=hi))
M, Pd = pd.DataFrame(rows), pd.DataFrame(paired)
M.to_csv(OUT / "models.csv", index=False); Pd.to_csv(OUT / "paired.csv", index=False)
print(M.round(3).to_string()); print(Pd.round(3).to_string())
for name in votes:
    print(name); print(pd.read_csv(OUT / f"confusion_{name}.csv", index_col=0).to_string())
