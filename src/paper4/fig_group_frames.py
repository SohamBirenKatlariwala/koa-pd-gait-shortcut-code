"""Paper 4, figure: one real video frame per diagnostic group (KOA-PD-NM, CC BY 4.0, research use), showing the
recording scene with the person visible; the face is lightly blurred. Selection rule (fixed, not chosen by eye):
person 001, first pass, moderate severity where the group has severities (KOA_MD, PD_MD; NM has none); the frame
in which the MediaPipe mid-hip is closest to the horizontal image centre. Output: figures/paper4/fig5_group_frames.pdf/png"""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V = ROOT / "data" / "koa-pd-nm" / "KOA-PD-NM"; MP = ROOT / "results" / "paper4" / "mediapipe" / "primary"
FIG = ROOT / "figures" / "paper4"
CLIPS = {"KOA": ("KOA/KOA_MD", "001_KOA_01_MD"), "PD": ("PD/PD_MD", "001_PD_01_MD"), "NM": ("NM", "001_NM_01")}


def find_npz(stem):
    hits = list(MP.rglob(f"{stem}.npz"))
    return hits[0] if hits else None


panels = []
for g, (sub, stem) in CLIPS.items():
    video = V / sub / f"{stem}.MOV"
    z = np.load(find_npz(stem)); img = z["img"]
    cap = cv2.VideoCapture(str(video)); W = cap.get(cv2.CAP_PROP_FRAME_WIDTH); n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    midx = (img[:, 23, 0] + img[:, 24, 0]) / 2
    ok = np.isfinite(midx)
    fi = int(np.nonzero(ok)[0][np.argmin(np.abs(midx[ok] - W / 2))])
    # landmark files may be computed at a different frame rate than the container; map by relative position
    vf = int(round(fi * n_vid / len(img)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, vf); _, fr = cap.read(); cap.release()
    P = img[fi, :, :2] * (fr.shape[1] / W)
    face = P[:11][np.isfinite(P[:11]).all(1)]
    if len(face):
        s = max(np.ptp(face[:, 0]), np.ptp(face[:, 1]), 20)
        x0, x1 = int(face[:, 0].min() - 0.9 * s), int(face[:, 0].max() + 0.9 * s)
        y0, y1 = int(face[:, 1].min() - 1.3 * s), int(face[:, 1].max() + 0.8 * s)
        x0, y0 = max(x0, 0), max(y0, 0)
        fr[y0:y1, x0:x1] = cv2.GaussianBlur(fr[y0:y1, x0:x1], (0, 0), 6)     # light blur: face not recognisable
    panels.append((g, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), stem, fi, vf))

fig, axs = plt.subplots(1, 3, figsize=(3.5, 0.95))
for ax, (g, im, stem, fi, vf) in zip(axs, panels):
    ax.imshow(im); ax.axis("off"); ax.set_title(g, fontsize=6.5, pad=2)
    print(g, stem, "landmark frame", fi, "video frame", vf, im.shape)
fig.tight_layout(pad=0.15, w_pad=0.3)
fig.savefig(FIG / "fig5_group_frames.pdf", dpi=300); fig.savefig(FIG / "fig5_group_frames.png", dpi=300)
