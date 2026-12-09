"""Paper 4 (plan v0.1): MediaPipe full on all 190 usable KOA-PD-NM clips.

primary : 50 fps originals with keep pattern 5:0,2,4 (-> 30 fps, matching the re-encodes); 30 fps clips as-is
native  : (sensitivity S1) 50 fps originals at native rate
np2     : second-person flag (num_poses=2) on all clips (nuisance feature)
Skips existing outputs and the 0-byte file. Usage: python src/paper4/run_mediapipe.py primary|native|np2 [workers]
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data" / "koa-pd-nm" / "KOA-PD-NM"
MODEL = ROOT / "models" / "pose_landmarker_full.task"
variant = sys.argv[1]
workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
OUT = ROOT / "results" / "paper4" / "mediapipe" / variant
LOG = ROOT / "results" / "paper4" / f"run_{variant}.log"

jobs = []
for v in sorted(D.rglob("*.MOV")):
    if v.stat().st_size == 0:
        continue                                   # 015_NM_02.MOV is empty in the archive
    c = cv2.VideoCapture(str(v)); fps = c.get(cv2.CAP_PROP_FPS); c.release()
    is50 = fps > 45
    if variant == "native" and not is50:
        continue
    extra = ["--fps", f"{fps:.6f}"]
    if variant == "primary" and is50:
        extra += ["--keep", "5:0,2,4"]
    if variant == "np2":
        extra += ["--num-poses", "2"] + (["--keep", "5:0,2,4"] if is50 else [])
    jobs.append((v, extra))


def job(item):
    v, extra = item
    out = OUT / v.parent.relative_to(D) / (v.stem + ".npz")
    if out.exists():
        return f"skip {v.stem}"
    t = time.time()
    p = subprocess.run([sys.executable, str(ROOT / "src" / "extract_mediapipe.py"), str(v), str(MODEL), str(out), *extra],
                       capture_output=True, text=True)
    ok = [l for l in p.stdout.splitlines() if "detection rate" in l]
    msg = f"{v.stem} " + (ok[0].split(": ", 1)[1] if ok else f"FAILED {p.stderr[-300:]}") + f" [{time.time() - t:.0f}s]"
    with open(LOG, "a") as f:
        f.write(msg + "\n")
    return msg


if __name__ == "__main__":
    LOG.parent.mkdir(parents=True, exist_ok=True)
    print(f"{variant}: {len(jobs)} clips, workers={workers}", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for i, m in enumerate(ex.map(job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {m}", flush=True)
