"""Repository source locations and exact historical baseline provenance."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[2]
PATHS = {'annotate_frames.py': 'src/evaluation/annotate_frames.py', 'auto_field_calibration_test.py': 'src/calibration/auto_field_calibration_test.py', 'auto_field_geometry.py': 'src/calibration/auto_field_geometry.py', 'auto_reconstruction_replay.py': 'src/visualization/auto_reconstruction_replay.py', 'auto_temporal_calibration.py': 'src/calibration/auto_temporal_calibration.py', 'auto_temporal_calibration_v2.py': 'src/calibration/auto_temporal_calibration_v2.py', 'ball_detection_test.py': 'src/experiments/ball_detection_test.py', 'benchmark.py': 'src/experiments/benchmark.py', 'benchmark_segmentation.py': 'src/experiments/benchmark_segmentation.py', 'benchmark_team_aggregation.py': 'src/experiments/benchmark_team_aggregation.py', 'benchmark_team_classifier.py': 'src/experiments/benchmark_team_classifier.py', 'benchmark_team_embeddings.py': 'src/experiments/benchmark_team_embeddings.py', 'benchmark_team_roles.py': 'src/experiments/benchmark_team_roles.py', 'benchmark_team_segmentation.py': 'src/experiments/benchmark_team_segmentation.py', 'build_possession_dataset.py': 'src/possession/build_possession_dataset.py', 'cached_player_tracker.py': 'src/tracking/cached_player_tracker.py', 'evaluate_detection.py': 'src/evaluation/evaluate_detection.py', 'extract_frames.py': 'src/utils/extract_frames.py', 'field_mapper.py': 'src/calibration/field_mapper.py', 'field_tracking.py': 'src/calibration/field_tracking.py', 'frame_processor.py': 'src/utils/frame_processor.py', 'main.py': 'src/main.py', 'player_detector.py': 'src/detection/player_detector.py', 'player_tracker.py': 'src/tracking/player_tracker.py', 'possession_estimator.py': 'src/possession/possession_estimator.py', 'possession_gap_test.py': 'src/experiments/possession_gap_test.py', 'possession_label_tool.py': 'src/possession/possession_label_tool.py', 'possession_v3_test.py': 'src/experiments/possession_v3_test.py', 'reconstruct_play.py': 'src/reconstruction/reconstruct_play.py', 'reconstruct_play_auto.py': 'src/reconstruction/reconstruct_play_auto.py', 'reconstruct_play_e4.py': 'src/reconstruction/reconstruct_play_e4.py', 'reconstruction_replay.py': 'src/visualization/reconstruction_replay.py', 'recovering_field_mapper.py': 'src/calibration/recovering_field_mapper.py', 'render_team_comparison.py': 'src/visualization/render_team_comparison.py', 'roster.py': 'src/classification/roster.py', 'run_experiments.py': 'src/experiments/run_experiments.py', 'sam_test.py': 'src/experiments/sam_test.py', 'snap_detection_test.py': 'src/experiments/snap_detection_test.py', 'team_classifier.py': 'src/classification/team_classifier.py', 'video_reader.py': 'src/utils/video_reader.py', 'video_writer.py': 'src/utils/video_writer.py'}
ORIGINAL_BASELINE_HASHES = ('755c05158b5707e14f771dac089ab49ec387bec6535204279ff156761f99fa1c', '4d4a7d2c54820882621b4c16f97630848ee955ac8faf12e28c8c304e12502df6')
MIGRATED_BASELINE_NORMALIZED = '88e2db9e57d6baf4866acb7fdec37c78cfb9a2135078a2afcbadb285a7b7aaa2'

def source_path(name):
    return ROOT / PATHS[name]

def baseline_matches(recorded):
    raw = source_path("reconstruct_play_auto.py").read_bytes()
    current = hashlib.sha256(raw).hexdigest()
    if recorded == current:
        return True
    normalized = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    return normalized == MIGRATED_BASELINE_NORMALIZED and recorded in ORIGINAL_BASELINE_HASHES
