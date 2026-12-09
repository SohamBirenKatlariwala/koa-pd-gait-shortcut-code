"""Paper 4 pipeline figure thumbnails: one frame per group (same selection rule as fig_group_frames.py, light face
blur) cropped around the person, and the same KOA frame with the MediaPipe skeleton drawn on.
Output: figures/paper4/thumb_{KOA,PD,NM,skeleton}.jpg"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V = ROOT / "data" / "koa-pd-nm" / "KOA-PD-NM"; MP = ROOT / "results" / "paper4" / "mediapipe" / "primary"
FIG = ROOT / "figures" / "paper4"
CLIPS = {"KOA": ("KOA/KOA_MD", "001_KOA_01_MD"), "PD": ("PD/PD_MD", "001_PD_01_MD"), "NM": ("NM", "001_NM_01")}
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 31),
         (24, 26), (26, 28), (28, 32)]

for g, (sub, stem) in CLIPS.items():
    z = np.load(next(MP.rglob(f"{stem}.npz"))); img = z["img"]
    cap = cv2.VideoCapture(str(V / sub / f"{stem}.MOV")); W = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    midx = (img[:, 23, 0] + img[:, 24, 0]) / 2; ok = np.isfinite(midx)
    fi = int(np.nonzero(ok)[0][np.argmin(np.abs(midx[ok] - W / 2))])
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi); _, fr = cap.read(); cap.release()
    P = img[fi, :, :2]
    face = P[:11][np.isfinite(P[:11]).all(1)]; s = max(np.ptp(face[:, 0]), np.ptp(face[:, 1]), 20)
    x0, x1 = int(face[:, 0].min() - 0.9 * s), int(face[:, 0].max() + 0.9 * s)
    y0, y1 = int(face[:, 1].min() - 1.3 * s), int(face[:, 1].max() + 0.8 * s)
    fr[max(y0, 0):y1, max(x0, 0):x1] = cv2.GaussianBlur(fr[max(y0, 0):y1, max(x0, 0):x1], (0, 0), 6)
    H = fr.shape[0]; cx = int(np.nanmean(P[11:29, 0]))
    half = int(0.42 * H)                                  # square-ish crop around the person, full height
    crop = fr[:, max(cx - half, 0):cx + half]
    cv2.imwrite(str(FIG / f"thumb_{g}.jpg"), cv2.resize(crop, (360, int(360 * crop.shape[0] / crop.shape[1]))),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    if True:
        sk = fr.copy()
        for a, b in EDGES:
            cv2.line(sk, tuple(np.int32(P[a])), tuple(np.int32(P[b])), (255, 255, 255), 5, cv2.LINE_AA)
        for j in range(11, 33):
            cv2.circle(sk, tuple(np.int32(P[j])), 7, (40, 90, 220), -1, cv2.LINE_AA)
        cv2.imwrite(str(FIG / f"thumb_{g}_full_sk.jpg"), cv2.resize(sk, (640, int(640 * sk.shape[0] / sk.shape[1]))),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        c2 = sk[:, max(cx - half, 0):cx + half]
        for name in ([f"thumb_{g}_sk.jpg"] + (["thumb_skeleton.jpg"] if g == "KOA" else [])):
            cv2.imwrite(str(FIG / name), cv2.resize(c2, (360, int(360 * c2.shape[0] / c2.shape[1]))),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(g, stem, "frame", fi)
