# Football AI — Engineering Log

This document tracks technical challenges, architectural decisions,
experiments, failed approaches, optimizations and measurable results
throughout development.

---

## EC-001: Video Processing Bottleneck

Date: December 24, 2026
Version: V0.1
Status: Identified — optimization deferred

### Problem
Video processing performance was limited primarily by
video encoding and writing.

### Investigation
Implemented component-level profiling using perf_counter
and memory monitoring using psutil.

Performed one warm-up run followed by five measured trials
on 518 frames of 1080p footage.

### Findings
- Average throughput: 76.97 FPS
- Average execution time: 6.73 seconds
- Average frame time: 13.00 ms
- Video reading: 31.9% of execution time
- Frame processing: 2.5%
- Video writing: 64.6%
- Average sampled peak RAM: 203.38 MB

### Potential Solutions
- Asynchronous video encoding
- Hardware acceleration
- Alternative video codecs
- Resolution optimization
- Optional video export during data extraction

### Decision
Defer optimization until ML inference is integrated
and the pipeline is profiled again.

---

## EC-002: Insufficient Player Detection Recall

Date: December 24, 2026
Version: V0.2
Status: Open

### Problem
The pretrained YOLO11n model fails to detect many
visible football players.

### Initial Configuration
- Model: YOLO11n
- Confidence threshold: 0.30
- Inference image size: 640
- Device: CPU
- Input resolution: 1920 x 1080
- Original footage quality: 720p

### Observations
- Frame 1: 17 people detected
- Frame 161: 12 people detected
- Frame 296: 14 people detected
- Frame 337: 13 people detected
- Frame 384: 6 people detected

Detection counts include non-player personnel.
Actual recall has not yet been measured.

### Hypotheses
- Insufficient inference resolution
- Small player size in wide-angle footage
- Confidence threshold filtering valid detections
- Limited model capacity
- Domain differences between general-purpose training
  data and football footage

### Proposed Experiments
- Increase inference resolution from 640 to 1280
- Tune confidence thresholds
- Compare YOLO11n, YOLO11s and YOLO11m
- Implement multi-resolution inference
- Evaluate tiled inference
- Fine-tune on football-specific data

### Evaluation Metrics
- Precision
- Recall
- F1 score
- Processing FPS
- Inference latency

### Results
Pending.

### Final Solution
Pending.

---

## EC-003: Player Occlusion and Overlapping Detections

Date: December 24, 2026
Version: V0.2
Status: Open

### Problem
Players positioned close together are frequently
missed or enclosed within a single bounding box.

### Observations
- Offensive and defensive linemen are frequently missed.
- Players in crouched positions are difficult to detect.
- Detection quality varies across consecutive frames.
- Multiple overlapping players sometimes share one detection.

### Proposed Solutions
- Higher-resolution inference
- Multi-scale object detection
- Tiled inference
- Non-maximum suppression threshold tuning
- Temporal tracking using ByteTrack
- Football-specific model training
- Helmet-assisted detection

### Results
Pending.

---

## EC-004: Referee and Sideline False Positives

Date: December 24, 2026
Version: V0.2
Status: Open

### Problem
The detector identifies referees and sideline personnel
alongside active football players.

### Root Cause
The pretrained model uses a generic person class
without football-specific role classification.

### Proposed Solutions
- Playing-field boundary filtering
- Jersey color classification
- Referee uniform classification
- Custom player and referee detection classes

### Results
Pending.

---

## EC-005: ML Inference Computational Overhead

Date: December 24, 2026
Version: V0.2
Status: Open

### Problem
Introducing neural network inference substantially
increased end-to-end processing time.

### Preliminary Results
- V0.1 throughput: 76.97 FPS
- V0.2 throughput: 12.62 FPS
- V0.2 execution time: 41.05 seconds
- V0.2 average frame time: 79.24 ms
- Preliminary throughput decrease: 83.6%

V0.2 results represent a single cold-start run,
including model initialization and downloading.
Controlled benchmarking is pending.

### Proposed Solutions
- Model quantization
- Intel OpenVINO acceleration
- Batch inference
- Frame skipping combined with tracking
- Model size optimization
- Parallel processing

### Results
Pending.

---

## EC-006: Helmet-Assisted Player Detection

Date: December 24, 2026
Version: V0.2
Status: Proposed

### Problem
Full-body detection struggles with overlapping offensive
and defensive linemen.

### Observation
Helmets remain distinguishable in some situations where
player bodies are heavily occluded.

### Proposed Solution
Develop a hybrid detection pipeline combining full-body
and helmet detection to recover partially obscured players.

### Engineering Challenges
- Matching helmets to corresponding bodies
- Preventing duplicate player detections
- Detecting small, distant helmets
- Correcting perspective errors caused by helmet height
- Obtaining football-specific training data

### Evaluation
Compare full-body, helmet-only and hybrid approaches
using player recall, precision and inference latency.

### Results
Pending.

---

## EC-007: Football-Specific Detection Constraints

Date: December 24, 2026
Version: V0.2
Status: Proposed

### Problem
Generic object detection models lack knowledge of
football-specific rules and player distributions.

### Proposed Solution
Incorporate domain knowledge into the detection pipeline.

### Constraints
- Normally 22 active players per play.
- Normally 11 players per team.
- Active players generally remain within field boundaries.
- Player movement should be physically plausible.
- Players generally wear identifiable team uniforms.

### Adaptive Inference Strategy
1. Run standard-resolution inference.
2. Filter non-player detections.
3. Evaluate detection completeness.
4. Trigger higher-resolution inference on difficult frames.
5. Merge predictions and remove duplicates.

### Limitations
Not every player is visible in every frame.
Detection count alone cannot establish accuracy.

### Results
Pending.

---

## EC-008: Establishing Detection Accuracy Ground Truth

Date: December 24, 2026
Version: V0.2
Status: In Progress

### Problem
Visual inspection alone cannot quantitatively establish
whether model modifications improve detection accuracy.

### Solution
Develop a custom annotation and evaluation pipeline.

### Implementation
- Extracted 20 evenly spaced frames from 518 video frames.
- Used NumPy for deterministic frame sampling.
- Saved frames using lossless PNG compression.
- Developed an interactive OpenCV annotation tool.
- Implemented bounding box coordinate scaling.
- Implemented JSON annotation storage.
- Added undo and session-resume functionality.
- Began manually annotating visible football players.

### Planned Evaluation
- Intersection over Union (IoU)
- One-to-one bounding box matching
- Precision
- Recall
- F1 score
- False positive and false negative analysis

### Limitations
The initial evaluation dataset contains frames from
one play. Independent test footage will be required
to establish generalization across games.

### Results
Pending completion of manual annotations.

---
## EC-015: Establishing Player Detection Accuracy Baseline

Date: December 24, 2026
Version: V0.2
Status: Baseline established

### Problem
The pretrained YOLO11n detector fails to consistently
identify football players in All-22 footage.

### Evaluation Methodology
- Manually verified 330 player instance annotations
  across 15 sampled frames.
- Generated segmentation masks using MobileSAM.
- Derived bounding boxes from segmentation masks.
- Implemented confidence-ordered one-to-one IoU matching.
- Used an IoU acceptance threshold of 0.50.

### Model Configuration
- YOLO11n
- Inference image size: 640
- Confidence threshold: 0.30
- CPU inference

### Baseline Results
- Precision: 78.68%
- Recall: 46.97%
- F1 Score: 58.82%
- Mean matched IoU: 81.14%
- True positives: 155
- False positives: 42
- False negatives: 175

### Findings
- More than half of annotated player instances were missed.
- Successfully matched detections demonstrated relatively
  strong bounding box localization.
- Frame-level recall ranged from 13.64% to 77.27%.

### Hypotheses
- Insufficient inference resolution.
- Reduced player visibility during camera zoom-out.
- Occlusion between offensive and defensive players.
- Limited capacity of the nano model.

### Next Experiment
Increase inference resolution from 640 to 1280 while
holding model weights and confidence threshold constant.

### Limitations
All evaluation frames originate from a single play.
Results represent a development benchmark.
Independent games are required to evaluate generalization.