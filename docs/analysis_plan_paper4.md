# Pre-defined analysis plan: Paper 4 (how much of video-based KOA/PD/NM classification is gait?)

Version 0.1, 2026-11-15.
- Written after the data-understanding audit (`notes/paper4_data_check.md`) and the novelty scan (`notes/paper4_novelty_2026-11-15.md`).
- **No classifier has been trained** and no gait comparison between groups has been computed. Changes go in the changelog.
- **Scope:** no data or question overlaps with Papers 1–3 (`docs/paper_scope_boundaries.md`).

## Working title
Shortcut learning in video-based gait classification of knee osteoarthritis and Parkinson's disease: a subject-level and acquisition-confound audit of the KOA-PD-NM dataset.

## Key fact that shapes the paper (from the audit)
Acquisition conditions are almost perfectly confounded with class:
- **Scene/site:** KOA vs PD+NM.
- **Recording days:** KOA 12–15 Jun, PD 16 Jun, NM 18–19 Jun 2019.
- **Encoding:** re-encoded 30 fps share is KOA 2/100, PD 14/31, NM 51/59.
- **Clip duration**, **framing**, **age** (NM 43.8, KOA 47–62, PD 66.5–70) and **sex** (KOA_EL 14F/1M, PD_ML 0F/6M).

Therefore the paper **does not claim diagnostic accuracy**. It quantifies how far non-gait information and evaluation leakage can explain reported accuracies, and what remains when gait-only features are evaluated at subject level.

## Data and units
- **Dataset:** KOA-PD-NM (Kour et al.; doi:10.17632/44pfnysy89.1; research use only).
- **Clips:** 191 files; `015_NM_02.MOV` is 0 bytes (empty in the archive) and is excluded. That leaves 190 passes, from 96 persons (94 with 2 passes).
- **Person key = CLASS_SEVERITY_ID** (IDs restart within each severity group; verified by timestamps, recording order and blurred-thumbnail checks).
- **Independent unit = person.** Passes are averaged per person (equal weight). Every split is grouped by person key.
- **Classes:**
  - **Primary task:** 3-class KOA / PD / NM.
  - **Secondary tasks:** KOA severity (EL/MD/SV, ordinal) within KOA; PD severity is **not** analysed (3 SV persons).

## Research questions
- **RQ1 (leakage):** how much does performance change between a *pass-level random split* (as in prior work) and *person-grouped CV*, using the identical pipeline, features and seeds?
- **RQ2 (shortcuts):** using person-grouped CV, how well do **nuisance-only** features classify KOA/PD/NM?
- **RQ3 (gait under control):** using person-grouped CV, do **gait-only** MediaPipe features beat (a) majority class, (b) age+sex-only and (c) nuisance-only models? Does adding gait to age+sex add information?
- **RQ4 (secondary):** KOA severity from gait features (ordinal), compared with an age-only baseline.

## Preprocessing (exact; chosen from the audit)
1. **Frame rate equalisation (primary):**
   - 123 camera originals are 50 fps. 67 are 30 fps re-encodes cut from 50 fps by keeping 3 of every 5 frames (gaps 40/40/20 ms).
   - Primary: the 50 fps originals are processed with **the same keep pattern** (`--keep 5:0,2,4`), so every pass has identical sampling. All time series use **nominal 30 fps time** (mean gap 33.3 ms), exactly as the re-encodes must be treated.
   - **Sensitivity:** native 50 fps for the originals.
2. **Pose:** MediaPipe Pose Landmarker **full**, image landmarks in pixels, at native 1920×1080 with no resizing. MediaPipe timestamps use true capture time (monotonic). Audio is never read.
3. **Walking segment** (rules fixed now; applied identically to all clips):
   - Keep frames where a pose is detected, mid-hip x is within 5–95 % of the frame width, and smoothed mid-hip x-velocity (0.5 s median, then 2 Hz low-pass) points in the pass direction with magnitude > 10 % of the clip median.
   - Take the **longest run** of such frames. For out-and-back clips (`002_NM_02`, `004_NM_02`), only the run in the labelled direction.
   - A segment must have ≥ 1.5 s and ≥ 4 detected steps, or the pass is excluded (counted per group).
4. **Direction and side:**
   - Right→left passes are **mirrored** (x → width − x), so all passes run left→right.
   - Legs are analysed as **near (camera-side) and far**, not left/right; after mirroring, near = right.
   - **Far-leg angles are not used** (visibility 0.35–0.65).
5. **Quality:** landmarks with visibility < 0.5 are set to NaN. Gaps ≤ 0.1 s are linearly interpolated. 4th-order zero-lag Butterworth at 6 Hz (fs = 30). A pass needs ≥ 80 % valid frames in the segment.
6. **Scale:** pixel distances are divided by the **median near-leg length** (hip→ankle, pixels) within the segment.
7. **Gait events (label-free):** steps are peaks of the horizontal ankle separation |x_ankle,1 − x_ankle,2| (unaffected by L/R swaps). Minimum spacing 0.25 s, prominence ≥ 0.1 leg lengths.

## Feature sets (computed per pass, averaged per person)
- **Gait (G):**
  - cadence (steps/min)
  - mean step time; step-time CV (variability)
  - step-time asymmetry (|odd − even step mean| / mean)
  - normalised speed (mid-hip x displacement per second / leg length)
  - normalised step length (speed × step time)
  - near-knee flexion range of motion and peak
  - near-hip flexion/extension range of motion
  - mean trunk lean (mid-hip → mid-shoulder vs vertical, signed forward after mirroring)
  - **Exploratory:** arm-swing amplitude (near wrist x-range / leg length).
- **Nuisance (N):**
  - fps/re-encode flag, bitrate, file size
  - clip duration, entry latency (first detected frame / s)
  - recording date (day index) and hour
  - background HSV mean (person-free median frame) and sharpness
  - body height in pixels and hip y (framing)
  - red-marker pixel fraction
  - second-person flag (`--num-poses 2`)
  - clothing colour (lower-body HSV inside the leg region)
  - pass direction
- **Demographic (A):** age, sex. Height is reported descriptively only.

## Models and evaluation
- **Classifier:** L2 logistic regression (multinomial), C = 1, class-balanced weights. Standardisation and class weights are fitted **on training folds only**. A random forest (500 trees, default settings) is a robustness check.
- **Primary protocol:** stratified **person-grouped 5-fold CV**, with folds fixed by seed. Repeated with 20 seeds that vary **only the fold assignment and model randomness**; the person-to-class labels are fixed.
- **Leakage protocol (RQ1):** the same pipeline on a **pass-level random 80/20 split** (passes of one person may fall on both sides), 20 seeds.
- **Metrics:**
  - **Primary:** person-level **balanced accuracy** (3-class).
  - Secondary: macro-F1, per-class recall, confusion matrix.
  - KOA severity: MAE in levels and quadratic weighted κ.
- **Baselines:** majority class; age+sex (A); nuisance (N); gait (G); A+G (incremental value of gait).
- **Uncertainty:** 95 % CIs from a **person-level bootstrap** of out-of-fold predictions (10,000 resamples; per-person values computed once and resampled, so duplicates are kept). The spread across seeds is also reported.
- **Comparisons (G vs N, G vs A, A+G vs A):** paired person-level bootstrap of the balanced-accuracy difference. Descriptive CIs only; no p-value claims.

## Sensitivity analyses (pre-specified)
- **S1:** native 50 fps instead of keep-3-of-5.
- **S2:** exclude the helper clip `001_PD_02_SV` and the 3 very long PD_SV clips.
- **S3:** **KOA vs NM only, restricted to originals at 50 fps**, which removes the encoding cue but not the site cue. This is reported as a limitation check.
- **S4:** random forest instead of logistic regression.
- **S5:** first pass only (seq 01) per person.

## Figures and tables (6 pages)
- Fig 1: confound map (scene, date, fps, age by group).
- Fig 2: random vs grouped performance (RQ1).
- Fig 3: balanced accuracy of majority / A / N / G / A+G (RQ2–3).
- Fig 4: confusion matrices for N and G.
- Table 1: inventory and exclusions.
- Table 2: feature definitions.
- Table 3: results with CIs.

## Limitations to state
- Site, day and encoding are inseparable from class, so no causal or diagnostic claims are made.
- Small PD group (16; 3 severe).
- Age and sex confounding.
- Monocular sagittal view: only near-leg angles are reliable.
- Clothing differences between groups.
- Single dataset.

## Changelog
- v0.1 (2026-11-15): initial plan, after the audit; no model trained.
- v0.2 (2026-11-16): implementation details fixed in `src/paper4/analyze_p4.py`, **before any classifier was run**:
  - **(a) Robust feature definitions:** range of motion = 95th − 5th percentile within the segment; peak = 95th percentile; trunk lean = mean signed angle; arm swing = 95th − 5th percentile of (near wrist x − near hip x) / leg length.
  - **(b) Imputation:** missing feature values use median imputation **inside each training fold** (`SimpleImputer` in the pipeline, together with the scaler).
  - **(c) Person-level grouped CV:** since each row is one person (passes averaged), stratified 5-fold CV on persons is person-grouped by construction. Across 20 seeds, the final out-of-fold label per person is the majority vote over seeds. BA CIs come from a person bootstrap of these voted predictions, and the seed range is reported.
  - **(d) Nuisance variables:**
    - taken from the audit table `results/paper4/explore/nuisance_by_clip.csv` (computed without labels)
    - recording day = days since 2019-06-01
    - second-person fraction from the `num_poses=2` run
    - clothing HSV = mean HSV in the near-leg bounding box on the mid-segment frame
  - **(e) RQ1 at pass level:** random stratified 80/20 split vs `GroupShuffleSplit` 80/20 by person, 20 seeds each, gait features, identical model.
  - **(f) RQ4 KOA severity:** multinomial logistic regression treated as nominal; ordinal agreement is reported with MAE and quadratic κ.
- **Feature smoke test (2026-11-16, before any classifier):**
  - 165 of 190 passes pass the pre-specified quality rules: 15 too few steps, 6 low valid, 4 segment too short.
  - Analysable persons: KOA 47 of 50, PD 14 of 16, NM 28 of 30.
  - **Differential exclusion:** PD_SV 4 of 5 passes (very slow walkers, < 4 steps detected) and NM 8 of 59 (very short clips) fail the step rule.
  - The rules are **not** changed post hoc. This is reported as a limitation, together with the per-group exclusion table.
- v0.3 (2026-11-16, **after** the primary results): two **exploratory** checks added and labelled post hoc in the paper.
  - **E1:** a nuisance-only model for KOA severity, added because severity groups were also recorded on different days.
  - **E2:** within PD and within NM, can gait features predict the re-encode flag (person-grouped CV)?
  - Neither changes any pre-specified analysis. Results are in `notes/paper4_results_summary.md`.
- v0.4 (2026-11-17): exploratory analysis added after internal review (`src/paper4/strict_nuisance.py`). Several pre-specified nuisance features (clip duration, time to first detection, file size, bitrate, apparent body and hip height) can partly reflect how a person walks. The same person-grouped pipeline was therefore repeated with a strict acquisition-only set (recording day and hour, re-encoding flag, background B, G, R, brightness, saturation, sharpness; 9 features) and with recording day alone. Labelled exploratory in the manuscript; the pre-specified results are unchanged.
- v0.5 (2026-11-17): exploratory background-pixel classifier (`src/paper4/background_classifier.py`): temporal-median person-free background (54x96), PCA(20) + LR in-fold, same CV; strict variant keeps only rows no person occupied in any clip (fixed mask).
- v0.6 (2026-11-26): writing change only. The Discussion's recommendation list is now a dataset-builder checklist table (Table tab:check). Each status is taken from the acquisition audit already reported; there is no new analysis.
