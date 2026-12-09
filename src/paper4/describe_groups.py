"""Paper 4, descriptive table: median [IQR] of gait and selected recording features by diagnostic group
(analysed persons, primary pipeline). Descriptive only, no inference. Output: results/paper4/group_descriptives.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_csv(ROOT / "results" / "paper4" / "primary_lr" / "persons.csv")
cols = ["age", "cadence", "step_time", "step_cv", "step_asym", "speed_ll", "step_len_ll", "knee_rom", "knee_peak",
        "hip_rom", "trunk_lean", "duration_s", "reencoded_30fps", "body_h_px_median"]
rows = []
for c in cols:
    r = dict(feature=c)
    for g in ["NM", "KOA", "PD"]:
        x = d.loc[d.cls == g, c].dropna()
        r[f"{g}_n"] = len(x)
        r[g] = f"{x.median():.2f} [{x.quantile(.25):.2f}, {x.quantile(.75):.2f}]"
    rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results" / "paper4" / "group_descriptives.csv", index=False)
print(d.cls.value_counts().to_dict())
print(out.to_string())
