# Is It Gait or the Recording? Shortcut Learning in Video-Based Diagnosis of Knee Osteoarthritis and Parkinson's Disease

Code and result tables for the paper of the same title. An acquisition audit of the KOA-PD-NM dataset and a comparison, under person-grouped cross-validation, of interpretable gait features with features that describe only the recording (day, scene, encoding, background pixels) for classifying knee osteoarthritis, Parkinson's disease and healthy gait.

## Contents

| Path | What it is |
|---|---|
| `src/angles.py` | Joint-angle definitions, gap filling and filtering, shared by MediaPipe and mocap data. |
| `src/figstyle.py` | Shared figure style for all four papers (IEEE: 3.5 in single column, 7.16 in double column). |
| `src/extract_mediapipe.py` | Run MediaPipe PoseLandmarker (Tasks API) on a video and save per-frame landmarks. |
| `src/run_mp_jobs.py` | Generic MediaPipe job runner for Papers 5-7 (2026-11-17). |
| `src/paper4/analyze_p4.py` | Paper 4 (plan docs/analysis_plan_paper4.md v0.1-v0.2): shortcut / leakage audit of KOA-PD-NM. |
| `src/paper4/background_classifier.py` | Paper 4, exploratory analysis 4A (added 2026-11-17 after internal review; plan v0.5). |
| `src/paper4/describe_groups.py` | Paper 4, descriptive table: median [IQR] of gait and selected recording features by diagnostic group (analysed persons, primary pipeline). Descriptive only, no inference. Output: results/paper4/group_descriptives.csv |
| `src/paper4/fig_group_backgrounds.py` | Paper 4, figure: the person-free scene each diagnostic group was filmed in. For each clip, the temporal-median background (54x96 RGB; the moving person is removed by the median) from the acquisition audit (results/paper4/explore/scene_bg.npz) is averaged within group (KOA, PD, NM). The dashed line marks the top of the floor strip that no person occupies in any clip; that strip alone classified 80% of persons. No person is visible: averaging and the temporal median remove people. Output: figures/paper4/fig5_group_backgrounds.pdf/png |
| `src/paper4/fig_group_frames.py` | Paper 4, figure: one real video frame per diagnostic group (KOA-PD-NM, CC BY 4.0, research use), showing the recording scene with the person visible; the face is lightly blurred. Selection rule (fixed, not chosen by eye): person 001, first pass, moderate severity where the group has severities (KOA_MD, PD_MD; NM has none); the frame in which the MediaPipe mid-hip is closest to the horizontal image centre. Output: figures/paper4/fig5_group_frames.pdf/png |
| `src/paper4/make_figures.py` | Paper 4 figures: acquisition-confound map, leakage (RQ1), feature-set comparison (RQ2/3), confusion matrices. Outputs: figures/paper4/fig{1..4}_*.pdf/.png |
| `src/paper4/make_thumbs.py` | Paper 4 pipeline figure thumbnails: one frame per group (same selection rule as fig_group_frames.py, light face blur) cropped around the person, and the same KOA frame with the MediaPipe skeleton drawn on. Output: figures/paper4/thumb_{KOA,PD,NM,skeleton}.jpg |
| `src/paper4/queue_p4.sh` | Shell wrapper that runs the analysis variants in order. |
| `src/paper4/run_mediapipe.py` | Paper 4 (plan v0.1): MediaPipe full on all 190 usable KOA-PD-NM clips. |
| `src/paper4/run_stats_p4.sh` | Shell wrapper that runs the analysis variants in order. |
| `src/paper4/strict_nuisance.py` | Paper 4, exploratory analysis added after internal review (2026-11-16; plan v0.4). |
| `docs/` | Pre-registered analysis plan(s) with dated amendments, written before outcomes were computed. |
| `results/` | Result tables (80 files: CSV, JSON, text summaries). Landmark files and videos are not included. |
| `data/<dataset>/` | Checksum manifests only (MD5/SHA-256 of the files we downloaded). The data are not included. |
| `models/SHA256SUMS` | SHA-256 of the MediaPipe Pose Landmarker model files used. |

Internal numbering: plans and script names still carry the working numbers used during the study (for example a script or plan titled 'Paper 6' or a runner stage `p6`). The README and the `Reproduce` steps below give the mapping used for this paper.

## Data (not included)

- **KOA-PD-NM**: Mendeley Data, doi:10.17632/44pfnysy89.1 (Kour et al.); licence: CC BY 4.0 record; README: research use only. Extract `KOA-PD-NM.rar` to `data/koa-pd-nm/KOA-PD-NM/` (191 `.MOV` files).

Check the downloaded files against the manifests in `data/<dataset>/`. The datasets' licences do not allow redistribution of videos or derived per-frame data, so neither is included here.

MediaPipe models: download `pose_landmarker_lite.task`, `pose_landmarker_full.task` and `pose_landmarker_heavy.task` from the MediaPipe Pose Landmarker model page into `models/`, and check them against `models/SHA256SUMS` (the results were produced with these exact files).

## Reproduce

Python 3.12 (versions used are in `results/ENVIRONMENT.txt`).

```
pip install -r requirements.txt
python src/paper4/run_mediapipe.py primary 2   # also: native, np2
bash src/paper4/run_stats_p4.sh              # primary and sensitivity analyses
python src/paper4/strict_nuisance.py && python src/paper4/background_classifier.py   # exploratory
python src/paper4/describe_groups.py
python src/paper4/make_figures.py && python src/paper4/fig_group_backgrounds.py && python src/paper4/fig_group_frames.py
```

Run the commands from the repository root. Each script's docstring lists its options and outputs. MediaPipe runs skip outputs that already exist, so they can be restarted.

## Notes

- All bootstrap intervals use fixed seeds, so the analysis scripts regenerate the tables exactly from the same landmark files.
- Path columns in the result tables are relative to the repository root.
- No video frames are included. Figures that show people use frames with faces blurred and are produced only from the licensed data on your own machine.
