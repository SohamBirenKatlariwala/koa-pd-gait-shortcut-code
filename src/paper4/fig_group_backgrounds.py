"""Paper 4, figure: the person-free scene each diagnostic group was filmed in.
For each clip, the temporal-median background (54x96 RGB; the moving person is removed by the median) from the
acquisition audit (results/paper4/explore/scene_bg.npz) is averaged within group (KOA, PD, NM). The dashed line marks
the top of the floor strip that no person occupies in any clip; that strip alone classified 80% of persons. No person is visible: averaging and the temporal median remove people.
Output: figures/paper4/fig5_group_backgrounds.pdf/png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EX = ROOT / "results" / "paper4" / "explore"; FIG = ROOT / "figures" / "paper4"
bg = np.load(EX / "scene_bg.npz")
scene = pd.read_csv(EX / "scene.csv")
top = (scene.hip_y_px_median - 0.6 * scene.body_h_px_median).min()
bot = (scene.hip_y_px_median + 0.6 * scene.body_h_px_median).max()
r0, r1 = int(np.floor(top / 1080 * 54)), int(np.ceil(bot / 1080 * 54))

groups = {"KOA": [], "PD": [], "NM": []}
for k in bg.files:
    groups[k.split("_")[1]].append(bg[k].astype(float) / 255.0)
fig, axs = plt.subplots(1, 3, figsize=(3.5, 0.95))
for ax, (g, ims) in zip(axs, groups.items()):
    m = np.mean(ims, axis=0)
    if m.shape[-1] == 3:
        m = m[..., ::-1]                       # stored BGR (OpenCV) -> RGB
    ax.imshow(np.clip(m, 0, 1), interpolation="bilinear", extent=(0, 96, 54, 0))
    ax.axhline(r1 + 1, color="white", lw=0.8, ls="--")   # rows below: floor strip no person ever occupies
    ax.set_title(f"{g} ({len(ims)} clips)", fontsize=6.5, pad=2); ax.axis("off")
fig.tight_layout(pad=0.15, w_pad=0.3)
fig.savefig(FIG / "fig5_group_backgrounds.pdf", dpi=300); fig.savefig(FIG / "fig5_group_backgrounds.png", dpi=300)
print("rows masked", r0, r1, {g: len(v) for g, v in groups.items()})
