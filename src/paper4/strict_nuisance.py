"""Paper 4, exploratory analysis added after internal review (2026-11-16; plan v0.4).

Concern: some pre-specified nuisance features can carry movement information
(clip duration, time to first detection, file size and bitrate, which scale with duration;
apparent body and hip height). This script re-runs the identical person-grouped pipeline with:
  N_strict  - acquisition-only features that cannot depend on how the person walks:
              recording day and hour, re-encoding flag, background colour (B, G, R), brightness,
              saturation and sharpness (9 features)
  N_day     - recording day alone
and compares them with the gait features (paired person-level bootstrap).
Output: results/paper4/strict_nuisance/{models,paired}.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
import analyze_p4 as A  # noqa: E402  (main() is guarded; only helpers are used)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "paper4" / "strict_nuisance"; OUT.mkdir(parents=True, exist_ok=True)
STRICT = ["rec_day", "rec_hour", "reencoded_30fps", "bg_B", "bg_G", "bg_R", "bg_V", "bg_S", "bg_sharp"]
SETS = {"N_strict": STRICT, "N_day": ["rec_day"], "N_full": A.NUIS, "G_gait": A.GAIT}
rng = np.random.default_rng(20261116)

persons = pd.read_csv(ROOT / "results" / "paper4" / "primary_lr" / "persons.csv")
y = persons["cls"].values
rows, oof = [], {}
for kind in ["lr", "rf"]:
    for name, cols in SETS.items():
        vote, bas = A.grouped_cv_predict(persons[cols].astype(float).values, y, kind)
        lo, hi = A.boot_ba(y, vote)
        rows.append(dict(model=kind, features=name, n_features=len(cols), n_persons=len(y),
                         ba=balanced_accuracy_score(y, vote), lo=lo, hi=hi,
                         seed_min=bas.min(), seed_max=bas.max()))
        oof[(kind, name)] = vote
paired = []
n = len(y)
idx = rng.integers(0, n, size=(10_000, n))
for kind in ["lr", "rf"]:
    for a, b in [("G_gait", "N_strict"), ("G_gait", "N_day"), ("N_full", "N_strict")]:
        va, vb = oof[(kind, a)], oof[(kind, b)]
        d = [balanced_accuracy_score(y[i], va[i]) - balanced_accuracy_score(y[i], vb[i]) for i in idx]
        paired.append(dict(model=kind, comparison=f"{a} - {b}",
                           diff=balanced_accuracy_score(y, va) - balanced_accuracy_score(y, vb),
                           lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
M, P = pd.DataFrame(rows), pd.DataFrame(paired)
M.to_csv(OUT / "models.csv", index=False); P.to_csv(OUT / "paired.csv", index=False)
print(persons.groupby("cls").rec_day.agg(["min", "max"]).to_string())
print(M.round(3).to_string()); print(P.round(3).to_string())
