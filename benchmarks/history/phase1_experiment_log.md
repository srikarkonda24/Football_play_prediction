# Football-AI — Phase 1 experiment log
Checkpoint: December 25, 2026 (Eastern time). This supplements the existing football_benchmarks.csv (Library version 13, 23 run rows through the human-seeded possession gap test). That earlier CSV is preserved unchanged. Results below are transcribed from user-provided terminal screenshots and chat, not independently rerun. Published research metrics are not project results.

## Permanent project rule — preserve every experiment (user directive, Dec 26, 2026)
This is a standing requirement for all phases of Football-AI, not only Phase 1. Log every observed numeric result, including partial runs, failures, regressions, contradictory runs, candidate counts, per-frame measurements, repeated trials and runtime outliers. Preserve original values and precision wherever available; never clean away inconvenient results, overwrite raw runs, or invent missing values. Record null/unavailable explicitly. Preserve source screenshot references or exact terminal/JSON outputs, dates, paths, commands, input and annotation versions/hashes, code revision/model weights/settings, and whether the run used a cache, fallback or manual intervention. Record the denominator, units, evaluation scope, uncertainty and method used for each metric. Distinguish observed, transcribed, derived, estimated and independently verified numbers. Record raw data before interpreting or aggregating; derived statistics must be reproducible from preserved records. Keep pre-change baseline, unsuccessful alternatives, and post-integration benchmarks. Prefer timestamped immutable JSON/CSV per run plus a human-readable experiment log; never depend on rerunning a changed pipeline to recover an original baseline. Where a script overwrites fixed filenames, preserve the original run before rerunning. Retain logs across project stages and keep raw observations available for eventual full project analysis. When possible, collect full source JSON/terminal logs instead of screenshots alone. Assistant can record supplied evidence and saved outputs, but cannot guarantee capture of unsent local terminal results or files; mark gaps, request missing raw artifacts when material, and do not claim complete capture until verified.

## 1. Preserve the early baseline
Original CSV includes detector comparisons (330 annotated player instances, 15 evaluation frames; earlier chat summaries, original logs unavailable), video I/O benchmark, spatial reconstruction and cache benchmarks. In particular:
- YOLO11n at 640: recall 46.97%, F1 58.82%. At 1280/conf 0.30: precision 70.86%, recall 70.00%, F1 70.43%, processing 8.17 FPS.
- YOLO11s at 1280/conf 0.30: precision 81.56%, recall 69.70%, F1 75.16%, 3.20 FPS. YOLO11m/l/x F1 75.61/75.94/76.26%, respectively; 0.95/0.54/0.34 FPS. These rows are historical summary evidence; rerun on frozen data if making a definitive comparative claim.
- Same play_03 reconstruction, 212 frames: first tracking-cache run 118.39 s; confirmed cache-hit replay 10.08 s (11.75x; 91.49% shorter). The cold miss was inferred from run order, not directly visible. This is a replay speedup, not a fresh-clip inference speedup.
- Manual geometry v2 cache-hit reconstruction: 212/212 calibrated frames, 18.48 s; no coordinate-accuracy claim.
- Direct ball test: 26 sampled frames, 18.39 s end-to-end; 18/26 candidate presence, 0/4 visually checked centers within 20 pixels. Candidate presence is not ball detection accuracy.
- Paired snap ROI test (5 frames): 0/5 -> 1/5 center hits, 59 -> 4 candidate boxes, 660.55 -> 556.01 ms prediction + extraction mean. Manual per-clip ROI, not a general pipeline solution.
- Human-seeded possession gap test: 19 inferred frames, 4 supplied anchors, 2/2 local visual checks; not independent general accuracy.

## 2. Automatic temporal field calibration
| Clip | Version | Frames | Mapped | Availability | Runtime (s) | FPS | Independent alignment RMSE (yards) |
|---|---|---:|---:|---:|---:|---:|---|
| 01 | v1 | 518 | 497 | 95.95% | 36.2613 | 14.285 | 0.349, 0.344 |
| 02 | v1 | 243 | 231 | 95.06% | 20.2512 | 11.999 | 0.202 |
| 03 | v1 | 212 | 136 | 64.15% | 13.7751 | 15.390 | 0.258, 0.340 |
| 03 | v2 | 212 | 210 | 99.06% | 27.5812 | 7.686 | 0.258, 0.340 |
| 04 | v2 | 323 | 223 | 69.04% | 27.9125 | 11.572 | None |
| 06 original source (341 fr) | v2 | 341 | 341 | 100% | 37.3986 | 9.118 | 0.315 |
| 06 revised source (340 fr) | v2 | 340 | 338 | 99.41% | 40.7861 | 8.336 | 0.504 |

Play_03 v2: 61 fallback attempts, 59 background-recovered frames, last calibrated 212; +74 mapped frames, +34.91 percentage points availability; roughly 2x runtime. No independent late-recovery error check. Availability and aligned agreement are not ground-truth coordinate accuracy. Relative x origin and possible 5-yard ambiguities remain.

## 3. Automatic reconstruction / full clip processing
| Clip/config | Frames | Mapped observations / total | Mapping coverage | Runtime (s) | Scope |
|---|---:|---|---:|---:|---|
| 03 auto replay v1 | 212 | 2629/3333 | 78.88% | 4.4157 | cached tracks / prior possession hypotheses |
| 03 auto replay v2 | 212 | 3314/3333 | 99.43% | 5.1165 | cached tracks / prior possession hypotheses |
| 04 unassisted | 323 | 2685/4284 | 62.68% | 232.8277 | fresh reconstruction |
| 06 original (341 fr) | 341 | 4987/7164 | 69.61% | 206.7735 | fresh reconstruction |
| 06 revised (340 fr) | 340 | 5166/6991 | 73.90% | 221.9450 | fresh reconstruction |

03 auto replay: 109 existing carrier-hypothesis frames; mapped 39 -> 87, last mapped 136 -> 202; segments 4 -> 8. This is coverage of prior anchor-conditioned hypotheses, not possession accuracy. No gap filling. 06 sources have different SHA256s, cannot be treated as a paired speed or accuracy comparison. 04 and 06 unassisted reports say possession not inferred; 06 team colors are unverified clusters. Source FPS not explicitly verified in these full-run screenshots; use video metadata before calculating speed normalized by duration. Full clip runtime is distinct from cached replay and individual calibration/classification timings.

## 4. Possession labels / feature dataset (play_03)
Human-inferred annotation intervals: frames 1–63 ID20, 76–94 ID11, 97–196 ID6; 182 labeled carrier frames, 30 unlabeled. Backed up endpoint annotations, expanded user-confirmed intervals. Carrier ID not present in cache on 27 labeled frames, missing mapping on 1; eligible 154/182 (84.62%). Distinguish missing tracker identity from labeling error; identity not independently validated. No trained model yet.
Feature output: 3314 rows, 154 positive, 2486 negative, 674 unlabeled. Features: speed_short, speed_long, acceleration, speed_longitudinal, speed_lateral, nearest_distance, mean_3_distance, neighbors_2yd, neighbors_5yd, nearest_closing_speed, offset_x, offset_y. Frame, track ID, and target are not inputs. No generalization claim from one play. Keep labeled targets out of inference.

## 5. Team classification and role filtering
A: original color-clustering baseline; no dedicated referee predictor.
B: fixed role/geometry heuristics and team clustering. Same video/cache/labels as A.
C: B role filter, SigLIP-base-patch16-224 vision embeddings + normalized equal aggregation + K-means; crops and sampling also differ from B. CPU.
D: same C crops/embeddings/filter/clustering, quality-weighted aggregation; C reproduced before D.

| Clip | Experiment | Correct / active-player labels | Accuracy | Assigned-only accuracy | Coverage | Ref TP / labeled ref | Ref predictions | Other assigned team | Runtime (s) |
|---|---|---|---:|---:|---:|---|---|---|---:|
| 06 | A | 33/65 | 50.77% | 55.00% | 92.31% | 0/6 | 0 | 24 | 3.989 |
| 06 | B | 49/65 | 75.38% | 85.96% | 87.69% | 1/6 | 2 | 2 | 3.419 |
| 06 | C | 35/65 | 53.85% | 64.81% | 83.08% | 1/6 | 2 | 3 | 109.016 |
| 06 | D | 36/65 | 55.38% | 65.45% | 84.62% | 1/6 | 2 | 3 | 109.008 (estimated uncached) |
| 03 | A | 42/70 | 60.00% | 60.87% | 98.57% | 0/5 | 0 | 0 | 1.100 |
| 03 | B | 42/70 | 60.00% | 60.87% | 98.57% | 0/5 | 0 | 0 | 2.018 |
| 04 | A | 23/44 | 52.27% | 53.49% | 97.73% | 0/2 | 0 | 0 | 0.851 |
| 04 | B | 22/44 | 50.00% | 53.66% | 93.18% | 0/2 | 2 | 0 | 1.383 / 1.488 |

06 C: 329 crops, embedding 106.01 s, model loading separately 24.446 s, clustering 0.012 s. D cached aggregation+loading 0.023 s; uncached figure estimated, excludes loading. B incorrectly filtered one active-player observation on 06, two on 04, zero on 03. B filtered 22 other observations on 06, none on 03/04.
Aggregate A: 98/179 = 54.75% team accuracy; B: 113/179 = 63.13%, +8.38 percentage points. B referee recall 1/13 = 7.69%, precision 1/4 = 25%. Total annotated observations 243 (179 active players, 13 referees, 24 other, 27 unknown). These are observations from five sampled frames per clip, not unique people. Unknown labels excluded from accuracy. Cluster labels aligned once per clip for evaluation; true team identifiers not inferred. Evaluation conditional on cached detections; not end-to-end player accuracy. No labels used for A/B/C/D inference.

### Reproducible result locations (local Windows repo)
- benchmarks/team_classification/play_06_04b013c2b3d1_86a4c8f4/experiment_A.json and experiment_B.json; C/D reported in same experiment family.
- benchmarks/team_classification/play_03_d6d6a38cbce2_daef8079/experiment_A.json and experiment_B.json.
- benchmarks/team_classification/play_04_67e49e2725b8_d64ebbf9/experiment_A.json and experiment_B.json.
- benchmarks/auto_temporal_calibration/play_XX/temporal_geometry.json (v1)
- benchmarks/auto_temporal_calibration_v2/play_XX/temporal_geometry.json (v2)

Clip 06 revised cache: play_06_3fe379c628b2992b4053.json; original: play_06_f4cf7f2ab2816740334c.json. Clip 03 cache play_03_5a098063206c87162b28.json. Clip 04 cache play_04_9c1e8ce8f5a73bd277f5.json.

## 6. Experiment E — preview and three-clip crop comparison
E preliminary mask preview: YOLO11s-seg, CPU, imgsz=1280, conf=0.10, class person, retina masks. Two runs of python src/benchmark_segmentation.py data/raw/play_03.mp4 on Dec 25. Settings from supplied script. Terminal screenshot records prediction time only, excluding download, file loading, decoding and rendering.

| Frame | Person masks both runs | Run 1 seconds | Run 2 seconds |
|---|---:|---:|---:|
|22|22|3.017|6.443|
|64|22|0.363|0.774|
|107|22|0.455|0.752|
|149|15|0.438|0.884|
|191|10|0.663|0.774|

Reported means 0.987 and 1.926 seconds. Excluding first prediction, 0.480 and 0.796 seconds from rounded timings. Cause of variability unverified. Equal counts do not establish identical masks or correct player identities. Repeated runs use the same preview filenames and may overwrite images. Visual review of five overlay/isolated pairs on play_03 completed. Most turf and shadows removed, white and orange jerseys distinguishable. Texas scoreboard logo false positive on 22 and 107. Missing orange shoulder pixels near line on 64, truncated legs on 107, missing upper body in congested area on 149, apparent split detection of orange runner on left on 191. Referee retained as expected for person detection. Combined masks cannot establish individual separation. Next inspect one mask per person on overlapping players, then run matched torso-color comparison. Qualitative only.
 The preview alone did not measure segmentation quality or team accuracy. The subsequent matched crop comparison is recorded below. Do not modify or use evaluation labels for training. Keep play_05 and further games untouched for held-out testing; separate train/validation/test by game. Check majority-class baseline and class balance.

### E controlled 2×2 comparison — play_03, first run
Source: user terminal screenshot Dec 25, 2026, 11:49 PM Eastern; raw JSON not independently inspected. Command: python src/benchmark_team_segmentation.py data/raw/play_03.mp4 data/cache/play_03_5a098063206c87162b28.json
Output: benchmarks/team_classification/play_03_d6d6a38cbce2_daef8079/experiment_E_20261226T044910204839Z.json
Same cached tracks, frozen B role filter, five evaluation frames, one-to-one mask-box matching at IoU >= 0.50, identical common crop samples, 16-bin/channel LAB histograms, per-track mean, two-cluster K-means (seed 42, n_init 20). Fixed torso approximation x 15–85%, y 20–60% of cached bbox. E's box-body control is not a reproduction of A/B (different features and samples).

| Variant | All active-player observations | Matched active-player observations | Team coverage |
|---|---:|---:|---:|
| E1 box_body | 55/70 = 78.57% | 54/68 = 79.41% | 69/70 = 98.57% |
| E2 mask_body | 66/70 = 94.29% | 66/68 = 97.06% | 69/70 = 98.57% |
| E3 box_torso | 67/70 = 95.71% | 66/68 = 97.06% | 69/70 = 98.57% |
| E4 mask_torso | 66/70 = 94.29% | 66/68 = 97.06% | 69/70 = 98.57% |

E2 vs E1: +15.71 percentage points (11 additional correct/70). E3 vs E1: +17.14 pp (12 additional correct/70, 80% reduction in incorrect/unassigned observations: 15 to 3). E2/E3/E4 tied on the matched subset at 66/68; the extra mask did not improve torso performance here. E3 vs historical A/B: +35.71 pp on this clip, but the change cannot be attributed solely to crop method. Paired mask coverage: 68/70 active-player observations; 79/81 cached sampled observations had valid common crops. Both unmatched active observations count in overall scoring; track-level predictions can cover observations without masks. Cluster-to-team alignment optimized separately for each evaluation subset and method; labels not used to fit clusters. These are team classification metrics conditional on cached detections, not tracking or segmentation mask accuracy.

| Frame | Common crops / cached observations | Segmentation masks | Prediction seconds |
|---|---:|---:|---:|
| 22 | 20/20 | 22 | 4.071 |
| 64 | 20/21 | 22 | 0.563 |
| 107 | 18/18 | 22 | 0.555 |
| 149 | 14/14 | 15 | 0.602 |
| 191 | 7/8 | 10 | 0.576 |

Total runtime 9.2101 s for all four variants on five sampled frames. Prediction times include first inference; not full-video throughput or standalone E3 runtime. Next: repeat unchanged E on play_04 and play_06 revised. Compare paired aggregate accuracy and coverage, separately benchmark standalone unmasked torso inference if it wins; preserve held-out play_05 and new games. Do not integrate based on one clip.

### E controlled comparison — play_04 and revised play_06
Source: user terminal screenshots Dec 25, 2026, 11:51 PM Eastern; JSON saved locally, not independently inspected. Same script, settings and previously saved labels/role filters, no per-clip tuning.

| Clip | Variant | All active-player observations | Matched active-player observations | Team coverage |
|---|---|---:|---:|---:|
| 04 | E1 box_body | 22/44 = 50.00% | 22/42 = 52.38% | 42/44 = 95.45% |
| 04 | E2 mask_body | 37/44 = 84.09% | 37/42 = 88.10% | 42/44 = 95.45% |
| 04 | E3 box_torso | 38/44 = 86.36% | 38/42 = 90.48% | 42/44 = 95.45% |
| 04 | E4 mask_torso | 40/44 = 90.91% | 40/42 = 95.24% | 42/44 = 95.45% |
| 06 | E1 box_body | 35/65 = 53.85% | 35/61 = 57.38% | 61/65 = 93.85% |
| 06 | E2 mask_body | 61/65 = 93.85% | 61/61 = 100.00% | 61/65 = 93.85% |
| 06 | E3 box_torso | 60/65 = 92.31% | 60/61 = 98.36% | 61/65 = 93.85% |
| 06 | E4 mask_torso | 61/65 = 93.85% | 61/61 = 100.00% | 61/65 = 93.85% |

| Clip | Frame | Common crops/cached | Masks | Prediction seconds |
|---|---:|---:|---:|---:|
| 04 | 33 | 17/19 | 21 | 2.749 |
| 04 | 97 | 19/19 | 25 | 0.280 |
| 04 | 162 | 4/4 | 5 | 0.300 |
| 04 | 227 | 11/11 | 20 | 0.287 |
| 04 | 291 | 9/9 | 11 | 0.306 |
| 06 | 35 | 19/21 | 27 | 3.477 |
| 06 | 103 | 17/17 | 22 | 0.504 |
| 06 | 171 | 12/12 | 13 | 0.503 |
| 06 | 239 | 10/11 | 14 | 0.609 |
| 06 | 307 | 16/39 | 45 | 0.579 |

Total runtimes for all four methods, five frames each: 04 = 5.5366 s, 06 = 8.903 s (03 = 9.2101 s). Common crops 60/62 on 04, 74/100 on 06; these exclude B-filtered IDs and failed matches/crops, so do not interpret as mask recall. Timestamped E files in existing team_classification clip/hash folders; prior A–D outputs retained. Commands identical to play_03 with corresponding video/cache.

### Aggregate E results (03, 04, 06)
Micro-average by labeled active-player observation; 179 total, 171 matched; 172 assigned across all variants. Frames and tracks are not independent unique-player samples.

| Method | Correct/all | All accuracy | Correct/matched | Matched accuracy |
|---|---:|---:|---:|---:|
| Historical A | 98/179 | 54.75% | not measured | not measured |
| Historical B | 113/179 | 63.13% | not measured | not measured |
| E1 box_body | 112/179 | 62.57% | 111/171 | 64.91% |
| E2 mask_body | 164/179 | 91.62% | 164/171 | 95.91% |
| E3 box_torso | 165/179 | 92.18% | 164/171 | 95.91% |
| E4 mask_torso | 167/179 | 93.30% | 167/171 | 97.66% |

E4 vs E1 +30.73 percentage points, 55 additional correct observations; error-or-unassigned count 67 -> 12 (82.09% reduction). E4 vs baseline A +38.55 pp and vs B +30.17 pp on same labeled observations, but features/sampling also changed, so not solely segmentation effect. E4 beats E3 by just 2/179 (+1.12 pp); E3 is a plausible simpler alternative, but E3 in this experiment still uses mask-matched sample selection. Test truly mask-free sampling, no segmentation inference, and measure runtime/accuracy independently. E4 is current best candidate, not final system. All-variant assignment coverage 96.09%, matched active observations 95.53%. No independent mask, tracker, referee, or end-to-end accuracy measured. Evaluation uses per-clip cluster permutation; does not infer named teams. Next: freeze selection/settings, evaluate on untouched play_05 and footage from different games, and compare standalone torso baseline against E4 including time and coverage. Role-filtering limitations remain.

### Held-out clip check — play_05, Experiment A (B/E pending)
Terminal screenshot Dec 25, 2026 11:58 PM Eastern. Source/cache frozen, 104 annotated observations in frames 41, 122, 204, 285, 366: 53 active player, 5 referee, 42 other, 4 unknown. A correct 46/53 (86.79%), assigned 47/53 (88.68% coverage), assigned-only accuracy 46/47 (97.87%). All 5 referees assigned to teams; 40/42 other observations assigned to teams. Referee recall 0%, no referee prediction. 83 classified track IDs; classification runtime 1.542 s. Baseline artifacts: benchmarks/team_classification/play_05_7d8189e9bab6_99e999c3/experiment_A.json. Cache: data/cache/play_05_3d0387774e7a9e96a9d5.json. No independent verification of JSON or full-video detection accuracy. Play_05 is held out from earlier team-classification method selection, not necessarily from all project development or a distinct game. A performed unusually well on team labels yet accepted 45 non-player observations as team members. Run unchanged B then E; report separately from three development clips until selection is finalized.

### Play_05 — automatic calibration failure and dependency failure (Dec 26, 2026, 12:02 AM Eastern)
Source: user terminal screenshots; original cache was reused (406 frames, 9468 detected observations, 83 uniform cluster track IDs). Automatic geometry investigated frames 1, 102, 203, 305, 406: first two grid_only (3 candidate lines each); remaining three no_grid. Relative candidates 0/5, automatic anchor absent; calibrated frames 0/406 and mapped observations 0/9468, both 0% availability; 13.92034 s cache-hit reconstruction runtime, detection-only output. No possession inferred. This is a recorded failure, not a coordinate accuracy metric. B aborted because temporal_geometry.json was missing; E aborted because B roles JSON was missing. No scores for B or E from these attempts. Keep clip in validation rather than discard. Proposed next step: explicit unfiltered E mode without role artifacts so appearance classification can be evaluated when geometry is unavailable; tag it separately from B-filtered E, preserve existing labels and outputs. Do not fabricate calibration or claim filtering success; investigate field-anchor robustness separately.

### Play_05 — E unfiltered fallback successful (Dec 26, 2026, 12:05 AM Eastern)
Terminal screenshot: role_filter_mode=unfiltered; same 104 labels from five sampled frames, all 53 active-player observations matched and assigned, no geometry or role filter. Four variants identical samples/settings; output benchmarks/team_classification/play_05_7d8189e9bab6_99e999c3/experiment_E_unfiltered_20261226T050528544952Z.json. Raw JSON not inspected.

| Variant | All and matched active-player accuracy | Coverage | Referees assigned team | Other assigned team |
|---|---:|---:|---:|---:|
| E1 box_body | 28/53 = 52.83% | 100% | 5/5 | 42/42 |
| E2 mask_body | 50/53 = 94.34% | 100% | 5/5 | 42/42 |
| E3 box_torso | 27/53 = 50.94% | 100% | 5/5 | 42/42 |
| E4 mask_torso | 50/53 = 94.34% | 100% | 5/5 | 42/42 |

E4 vs E1 +41.51 pp (22 additional correct observations), E4 vs E3 +43.40 pp (23 additional). E4 vs historical A +7.55 pp (4 additional correct observations; coverage 88.68% -> 100%, with different features/sampling). E4 and E2 tie. Masks appear useful when no role filtering present; non-player cluster contamination may contribute to poor rectangular crop results, cause not proven. All 47 referee/other observations assigned teams, so no role filtering success. This is separate from the B-filtered development aggregate; evidence supports mask-based appearance even without calibration, not general held-out end-to-end accuracy.

| Frame | Common crops/cached | Masks | Prediction seconds |
|---|---:|---:|---:|
| 41 | 43/43 | 53 | 3.647 |
| 122 | 38/41 | 47 | 0.551 |
| 204 | 18/18 | 37 | 0.572 |
| 285 | 0/0 | 9 | 0.477 |
| 366 | 2/2 | 2 | 0.506 |

Total common crops 101/104. Runtime 8.0936 s for four variants on five frames. Notable: frame 285 has zero cached observations yet 9 segmentation masks; investigate visually whether players are missed or clip is no longer live; counts alone cannot establish detector/track recall. Next: same unfiltered experiment on development clips to isolate role-filter contribution or new-game validation, then address referee/field boundary filtering and calibration robustness. V2 fallback tested successfully on user's footage.

### Play_07 — independent clip preparation (Dec 26, 2026)
Uploaded file inspected with ffprobe: 1920 x 1080, 30/1 FPS, 317 frames, duration 10.566667 s. Uploaded source SHA256 02867b13818b85942ffd9d4a8fd1f3581b91a3bdfbf5b9705192a30439d64f3e. Original main pipeline command requested: python src/reconstruct_play_auto.py data/raw/play_07.mp4; results pending. Verify local source hash matches before treating as the same file. Keep original baseline video and cache before integration, then compare frozen E variants and separately measure standalone runtime.

### Play_07 — original pipeline baseline (Dec 26, 2026, 12:17 AM Eastern)
Screenshot: Screenshot 2026-12-26 001708.webp (Library libfile_de78b682df9c8191b24140e6aec152ab). Source hash matches uploaded footage above. 317 frames; automatic anchor frame 1; 312 mapped/calibrated frames; availability 98.42271293375394%; fallback attempts 73; background-recovered frames 68; last calibrated frame 314; calibration runtime 42.76386359997559 s; calibration processing FPS 7.4128007460995855; independent checks empty. Calibration output benchmarks/auto_temporal_calibration_v2/play_07/temporal_geometry.json. Reconstruction: 5842 detections, 4666 mapped observations, mapping coverage 79.86990756590208%, runtime 239.0087416000315 s, 95 uniform-cluster track IDs, possession not inferred, teams unverified uniform clusters. Cache data/cache/play_07_edf3d41b8741dc059413.json. Cache hit/miss not shown in provided terminal excerpt, do not assume. Output data/processed/play_07_unassisted_reconstruction.mp4, Library libfile_b3dc3f6aa99081919a5efb76cbf515c5. Derived throughput 1.32631 FPS and 22.61912 processing seconds/source-video second (317/30 s). Calibration availability/mapping coverage not correctness.

Uploaded output ffprobe: 1080 x 1350, 30 FPS, 317 frames, 10.566667 seconds. Visual spot check frames 26 (0.83 s, 30/30 mapped/detected, propagated), 121 (4.00 s, 18/18, propagated), 241 (8.00 s, 10/18, background_recovered). BYU blue jerseys and Utah red jerseys; red cluster A and blue cluster B, gray unknown. Several red-jersey active players in blue boxes (e.g. tracks 4 and 10 at frame 26, track 46 at frame 241); sideline individuals included; referee boxes visible. This is visual evidence of team errors, not a quantified accuracy estimate. Need blind labels and A/B/E before integration. Preserve baseline output separately before rerendering.

### Play_07 — original classifier A (Dec 26, 2026, 12:21 AM Eastern)
Source screenshot Library libfile_871401ecfcf48191ad4de24de8496949. Command python src/benchmark_team_classifier.py data/raw/play_07.mp4 data/cache/play_07_edf3d41b8741dc059413.json. Cache SHA256 9f8e502265253eb63db20f77a8717dd8b2abacc600c44b4449081b9a2bb81a94. Sampled frames 32, 96, 159, 222, 286. Correct 25; assigned 44; active player denominator 51 inferred from reported 49.02% accuracy and 86.27% coverage; assigned-only 56.82%. 19 assigned incorrectly and 7 unassigned (derived). 5 referee and 36 other observations assigned teams; referee precision null, recall 0%. Full labeled class totals not visible in screenshot, pending raw report or next run. Cluster mapping 0=B, 1=A; classification 2.142 s, 95 track IDs; baseline source SHA256 755c05158b5707e14f771dac089ab49ec387bec6535204279ff156761f99fa1c. Output benchmarks/team_classification/play_07_02867b13818b_9f8e5022/experiment_A.json. Team accuracy conditional on cached observations, not end-to-end tracking. Next unchanged B then E with same cache/labels.

### Play_07 — B and E filtered, independent game validation (Dec 26, 2026, 12:23–12:24 AM Eastern)
Sources: screenshots Library libfile_91e3256a0b0c8191b98e3e6f91fffd61 (B), libfile_90ed513fd6008191805e28b0bf0e3604 (E). 97 labeled cached observations, 51 active-player, 5 referee, 38 other, 3 unknown, consistent frozen labels across A/B/E. Frames 32,96,159,222,286. Source/cache hashes same as A. B correct 25/51 =49.02%, assigned 40/51=78.43%, assigned-only 62.5%, cluster mapping 0=B 1=A; 4/5 referees and 25/38 other assigned team; referee precision null, recall 0%, TP 0, predicted refs 0; 0 active players filtered, 13 nonplayers filtered. 73 classified and 23 filtered track IDs; classification 5.164 s including two video passes excluding prior calibration. B output experiment_B.json in same clip folder. A class totals confirmed by B.

| E variant | Correct/all | Correct/matched | Coverage | Ref assigned | Other assigned |
|---|---:|---:|---:|---:|---:|
| E1 box_body | 50/51 =98.04% | 50/51 =98.04% | 100% | 4 | 26 |
| E2 mask_body | 50/51 =98.04% | 50/51 =98.04% | 100% | 4 | 26 |
| E3 box_torso | 50/51 =98.04% | 50/51 =98.04% | 100% | 4 | 26 |
| E4 mask_torso | 50/51 =98.04% | 50/51 =98.04% | 100% | 4 | 26 |

E mode B_filtered. E all four tied; improvement vs A/B +49.02 percentage points (25 more correct/51), but segmentation adds no measurable improvement over E1 here. E differs from A/B in histogram features, sampling, and aggregation; cannot attribute improvement solely to masks. Prior 03/04/06 and 05 results remain separate. E matched active 51/51, all assigned; one incorrect each, identities of errors may differ. 4 referees and 26 other observations assigned team, role filtering remains weak, despite higher player accuracy. E total runtime 8.7506 s (four variants, five frames). Raw output experiment_E_B_filtered_20261226T052416553362Z.json under same folder. Not tracking accuracy.

| Frame | Common crops/cached | Masks | Prediction seconds |
|---|---:|---:|---:|
| 32 | 32/32 | 40 | 3.728 |
| 96 | 21/21 | 34 | 0.451 |
| 159 | 8/8 | 16 | 0.467 |
| 222 | 16/17 | 21 | 0.503 |
| 286 | 7/19 | 27 | 0.473 |

84/97 common crops; excludes role-filtered/unmatched observations. New-game validation supports revised E color pipeline, not necessarily segmentation on this particular clip. Next visual replay B vs E4 (render_team_comparison.py) and true mask-free vs masked standalone timing/accuracy benchmark before integration. Renderer uses B recomputed assignments and E stored sampled assignments; per-frame masks for display separate from inference timing.

## 7. Benchmark protocol going forward
Before every component change: preserve raw video hash, cache hash, exact code/git commit, model weights/version, device, resolution, FPS, decoded frames and source duration, settings, evaluation labels/version and command. Preserve per-run raw outputs (do not rely on latest summary files overwritten by reruns). Record stage timings and total elapsed, separately cold cache and warm cache, processing FPS and seconds per source-video second; control hardware/settings, repeat timing tests where practical. Keep failure and regression results.
- Detection: precision, recall, F1, mAP50 and mAP50–95, crowded-player recall.
- Tracking: HOTA, IDF1, ID switches, fragmentation, coverage, with actual persistent-ID ground truth.
- Classification: class-wise precision/recall, overall and assigned-only accuracy, assignment coverage, active-player false filtering, referee/staff metrics. 
- Calibration: availability AND held-out landmark error (median/p95 yards); visual drift, relative vs absolute coordinates.
- Possession: top-1 carrier accuracy, unknown coverage, conditional and end-to-end accuracy, per-play type, event F1 and transition timing; hold out entire games.
- Segmentation: mask IoU against hand-labeled subset, mask-to-box matching coverage, runtime.
- SWE: cold/warm end-to-end runtime, normalized throughput, per-stage timings, peak memory, failures, reproducibility.

## 8. Interview/resume evidence candidates
Supported with appropriate scope: paired cache replay 118.39 -> 10.08 s (~91.5% elapsed reduction on one clip, not cold inference); automatic field calibration availability 64.15 -> 99.06% on play_03 (+34.91 pp, not accuracy); team classifier A/B 54.75 -> 63.13% aggregate across 179 sampled player observations, with regressions on 04 and no improvement on 03. E4 team classification 93.30% (167/179), vs controlled E1 62.57% (112/179), +30.73 pp over three development clips; historical A 54.75% on same observations but features/sample selection also changed. Current values are intermediate, not final targets. Do not claim trained custom possession, 90% accuracy, real-time full pipeline, or complete 22-player reconstructions before validation. Explain failed experiments C/D and why controlled testing matters. Published research results are not our own.


## 9. Visual-validation checkpoint — Play 07 B vs E4 (Dec 26, 2026)
Permanent process addition: pair numerical component evaluation with visual validation where practical; preserve synchronized before/after videos, note actual visible failure cases, and distinguish sampled visual review from full-video accuracy. Phase 1 only: focus on a trustworthy standalone perception/reconstruction engine before prediction. User reports 5 hours active project work (self-reported).
Uploaded video play_07_B_vs_E_20261226T052654734650Z.mp4, Library libfile_c5779b0a7cec8191af826a18b3f57ec5, original 29,675,239 bytes. Verified metadata 1920×610, 30 FPS, 317 frames, 10.566667 s. Qualitative frame spot checks (1-based frames 26, 96, 159, 222, 286): B frequently assigns Utah red-jersey players blue boxes, including isolated players near the 30-yard line (26), running players near lower edge (96), midfield (159), and downfield runner (222). E4 corrects visible examples; blue BYU players more consistently blue. Both still assign team colors to sideline individuals (especially 26 and 222); apparent overlapping/merged players during tackle at 286 remain a tracker/mask issue. Prior B and E scores 25/51 and 50/51 respectively, not new measured accuracy; replay renders stored sampled track classifications, same cached tracks, and per-frame segmentation overlays; masks do not prove improved detection/tracking. No runtime JSON supplied, so rendering performance and mask matching counts unavailable. User sees clear improvement. Next: integrate candidate E4 while retaining baseline; then boundary/role filtering. Visual validation of five frames only, not full-video ground truth.
Temporary scratch incident: an erroneous wildcard ffmpeg command overwrote temporary MP4 copies; stopped immediately. Original saved comparison video was rematerialized and verified before review; durable Library files were not modified. Do not use affected scratch MP4 copies as sources; recover exact originals if needed.

### Integrated E4 candidate implementation (Dec 26, 2026)
Created reconstruct_play_e4.py (Library libfile_8998053eb43c8191a475c8b248921174; SHA256 70a89ce8b0f89ae6be6cf5f8457b728887f435be4193fc225caf278fec7a71db). New entry point preserves original reconstruct_play_auto.py and A/B/E benchmarks; either E4 or B-like original clustering with the same B role guesses. Reuses existing cached tracking, automatic calibration and exact E helpers (including all four valid crops required for paired E4 reproduction). Default five midpoint samples; optional additional frame stride is a separate experiment. Predictions frozen before optional evaluation; arbitrary clip-local cluster identifiers, no named team inference. New timestamped folder includes run config, predictions, top-down video, track CSV and summary with stage timings/source hashes/coverage; fresh calibration uses isolated run folder. Yellow role guesses remain visible, not treated as verified nonplayers. Original baseline classifier actually uses generic HSV turf removal and torso median LAB; E4 uses masked torso LAB histograms and cluster aggregation. Corrected characterization: improvement vs A is not solely due to segmentation.
Validation here: Python compilation passed; mock integration test with actual E feature extraction and K-means, 3 synthesized frames, 3 tracks (one filtered referee), 2 valid crops per sampled frame, 2 classified tracks with distinct clusters, 3 samples each. Mock image/model only, no real detector accuracy or runtime inference. sklearn emitted warning about unavailable physical core count, fell back to logical count. Local Windows end-to-end run pending; OpenCV and Ultralytics unavailable in this execution environment. First command: python src/reconstruct_play_e4.py data/raw/play_07.mp4 --cache data/cache/play_07_edf3d41b8741dc059413.json --reuse-geometry. Compare five-sample score to prior E4 50/51, preserve failures, review video, then separately test denser sampling for coverage and runtime.


### Integrated E4 — first successful real-video run, Play 07 (Dec 26, 2026, 12:45 AM Eastern)
Evidence: screenshots libfile_0a029f6c864481918586b4507d7349b3, libfile_889f93d4ab608191a7a7fc1ea4872372, libfile_d41187bf2780819187c10e7bd2f6c8f2, libfile_f49c5aa11ac48191a27cae95682d16bf. Transcribed, not independently rerun. Run folder benchmarks/integrated_e4/play_07_e4_20261226T054425540776Z. Command as specified above, reused geometry and cached tracks. Original source and cache hash match earlier Play 07. User-pasted script has different SHA256 from saved compact candidate (formatting may differ; not verified equivalence); full script/dependency/field/temporal/weights/labels hashes automatically recorded in local summary.json. Model yolo11s-seg.pt, 1280, confidence .10, CPU, retina masks true, match IoU .50, stride 0, B heuristics. 317 frames, 30 fps, 10.566666666666666 source seconds; 5842 detections, 4462 assigned observations, assignment coverage 76.37795275590551%, 4666 mapped observations, 312 calibrated frames, 56 classified track IDs, 23 filtered IDs. Sample frames 32,96,159,222,286; valid crops 32,21,8,16,7 (84 total). Labeled observations 97, unknown 3, labeled active players 51, refs 5, other 38; assigned 51, correct 50, mapping 0=B 1=A. Accuracy and assigned-only 98.04%, team coverage 100%; refs assigned team 4, others 26; referee precision null, recall 0%, true positives 0, predictions 0; active players filtered 0, nonplayers filtered 13. Exact sampled accuracy reproduced; not full-video tracking accuracy. 76.38% assignment coverage across all cached observations includes unknown and nonplayers; not expected to reach 100% indiscriminately.
Stage timings seconds: tracking/cache 0.20010499999625608; geometry 0.005413200007751584; role 2.9976129999849945; render 18.021362200030126; model load 0.21213619998889044; clustering 0.19155580003280193; classification 15.087281099986285; total 36.576214500004426; processing FPS 8.666834562662618; seconds per source video second 3.461471403785908. Cached replay with reused geometry, not comparable directly to original fresh pipeline 239.0087s. Per-frame diagnostics visible (frame: cached/masks/matched/valid; prediction s; extraction s): 32:32/40/32/32;7.69235770002706;0.2714162999764085. 96:21/34/21/21;0.851178599987179;0.17712459998438135. 159:8/16/8/8;0.8197276000282727;0.07648260000860319. 222:17/21/17/16;0.8655485000344925;0.16932190000079572. 286:19/27/[not shown]/7; timings not visible. Partial samples-per-track screenshot only: 1:2,2:2,3:5,4:2,5:5,6:1,7:1,8:2,10:2,11:5,12:2,14:1,15:1,16:1,17:1,18:1,19:1,20:1,22:2,25:1,24:1,46:4,55:1,56:2,66:1,80:1,608:1; remaining IDs not shown. Preserve complete local summary.json and predictions/CSV/video/run config. Request upload of actual summary.json for full archival and reconciliation. User asks whether historical metrics can be retrieved; yes saved local run artifacts and historical log, not every early raw value recoverable; next refactor centralized immutable logger and test manifests. Visual validation of integrated reconstruction pending.


### Integrated E4 visual validation — Play 07 (Dec 26, 2026)
Uploaded reconstruction.mp4, Library libfile_8d2116fc93488191b7e9b851cbd65ba9, SHA256 940d2175e51f767f146ce428e7f8afa27060cc57ef1dc2ee75f790d385011838, 20,014,880 bytes. Verified 1080×1268, 30 FPS, 317 frames, 10.566667 s. Visual spot checks 1-based frames 32,96,159,222,286, displayed mapped/detected counts 32/32,21/21,8/8,14/17,5/19; geometry status propagated throughout those samples. Both source overlay and field map display consistent clip-local cluster color convention, but blue-uniform BYU is usually rendered red and red-uniform Utah blue (cluster-to-team 0=B,1=A in benchmark; arbitrary palette, not a classification error). No named-team assignment in inference. Aim for representative jersey-color display or explicit cluster labels in future, do not use eval labels to select inference colors. Sideline people still have team boxes (e.g. frames 32,222), visible near field edge on map and historical trajectories; frame 286 yellow role guesses and substantial drop in mapped/detected observations, crowded tackle boxes overlap. Paths exhibit apparent jitter, short fragments and unexplained points near sidelines; cannot establish accuracy or ID switches without explicit ground truth. Video confirms synchronized visual output, not full-video accuracy. Retain video alongside prior raw benchmark and B/E comparison. Current next tasks: inspect role/boundary filtering, coverage and tracking/calibration separately, preserve historical artifacts; planned file organization and centralized logging before further feature work.

### Source reorganization checkpoint — Dec 26, 2026
Prepared against 41 distinct uploaded Python files (42 uploads, one duplicate). Previous pushed checkpoint observed in terminal: 322994c, feature/field-mapping. 23 original files adjusted for package imports and file references; 18 moved byte-for-byte. Tracker source hash unchanged. No algorithm changes intended. Migration dry-run, compilation, static import resolution, installation with partially moved sources, synthetic archival of before/after values and failure status, and historical-hash rejection after edit passed locally. Actual Play 07 ML regression is pending on user's Windows machine. The synthetic logger test is not a football result and must not enter accuracy claims. Central history archives existing raw numeric files and future logged runs; older overwritten files cannot be recovered from this migration.
