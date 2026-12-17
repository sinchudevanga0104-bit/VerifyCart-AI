"""Unboxing video analyzer combining OpenCV keyframes with object/defect tracking."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ml.accessory_detection.predictor import detect_accessories
from ml.damage_detection.predictor import detect_visible_damage
from ml.video_analysis.frame_extractor import (
    ExtractedKeyframe,
    extract_unboxing_keyframes,
)


@dataclass(frozen=True)
class VideoAnalysisOutput:
    """Complete unboxing video analysis summary persisted in verification records."""

    status: str  # "analyzed" | "analyzed_frames_only" | "no_sharp_frames"
    duration_sec: float
    fps: float
    sampled_frames: int
    blurry_frames_skipped: int
    redundant_frames_skipped: int
    keyframes_saved: int
    evidence_frames: list[dict[str, Any]]
    object_tracks: list[dict[str, Any]]
    observations: list[dict[str, Any]]
    detected_accessories: list[str]
    defects: list[dict[str, Any]]
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize video analysis summary."""
        return asdict(self)


def _build_object_tracks(
    keyframes: list[ExtractedKeyframe],
    accessory_detections: list[dict[str, Any]],
    defect_detections: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Track detected objects and defects chronologically across extracted keyframes."""
    grouped: dict[tuple[str, str], list[tuple[ExtractedKeyframe, float]]] = defaultdict(
        list
    )

    for det in accessory_detections:
        idx = int(det.get("image_index", -1))
        if 0 <= idx < len(keyframes):
            grouped[("accessory", str(det["accessory_class"]))].append(
                (keyframes[idx], float(det.get("confidence", 0.0)))
            )

    for det in defect_detections:
        idx = int(det.get("image_index", -1))
        if 0 <= idx < len(keyframes):
            grouped[("defect", str(det["defect_type"]))].append(
                (keyframes[idx], float(det.get("confidence", 0.0)))
            )

    tracks: list[dict[str, Any]] = []
    for (kind, label), hits in sorted(grouped.items()):
        hits_sorted = sorted(hits, key=lambda h: h[0].timestamp_sec)
        first_kf = hits_sorted[0][0]
        last_kf = hits_sorted[-1][0]
        frame_names = sorted({kf.filename for kf, _ in hits_sorted})
        tracks.append(
            {
                "kind": kind,
                "label": label,
                "first_seen_sec": first_kf.timestamp_sec,
                "first_seen_label": first_kf.timestamp_label,
                "last_seen_sec": last_kf.timestamp_sec,
                "last_seen_label": last_kf.timestamp_label,
                "frames_seen": len(frame_names),
                "max_confidence": round(max(conf for _, conf in hits_sorted), 4),
                "evidence_frames": frame_names,
            }
        )

    tracks.sort(key=lambda t: (t["first_seen_sec"], t["label"]))
    return tracks


def _build_observations(
    keyframes: list[ExtractedKeyframe],
    accessory_detections: list[dict[str, Any]],
    defect_detections: list[dict[str, Any]],
    *,
    models_active: bool,
) -> list[dict[str, Any]]:
    acc_by_idx: dict[int, list[str]] = defaultdict(list)
    for det in accessory_detections:
        idx = int(det.get("image_index", -1))
        acc_by_idx[idx].append(str(det["accessory_class"]))

    def_by_idx: dict[int, list[str]] = defaultdict(list)
    for det in defect_detections:
        idx = int(det.get("image_index", -1))
        def_by_idx[idx].append(str(det["defect_type"]))

    observations: list[dict[str, Any]] = []
    seen_object_sets: set[tuple[str, ...]] = set()

    for idx, kf in enumerate(keyframes):
        objs = sorted(set(acc_by_idx.get(idx, [])))
        defs = sorted(set(def_by_idx.get(idx, [])))

        if models_active:
            parts: list[str] = []
            if objs:
                key = tuple(objs)
                prefix = "Visible objects" if key in seen_object_sets else "Objects revealed"
                seen_object_sets.add(key)
                parts.append(f"{prefix}: {', '.join(objs)}")
            if defs:
                parts.append(f"Defect flagged: {', '.join(defs)}")
            summary = (
                " | ".join(parts)
                if parts
                else "Sharp unboxing frame captured (no target objects detected)"
            )
        else:
            summary = (
                f"Sharp keyframe captured (Laplacian sharpness {kf.blur_score:.1f})"
            )

        observations.append(
            {
                "timestamp_sec": kf.timestamp_sec,
                "timestamp_label": kf.timestamp_label,
                "observation": summary,
                "evidence_frame": kf.filename,
                "detected_objects": objs,
                "detected_defects": defs,
            }
        )
    return observations


def analyze_unboxing_video(
    video_path: Path,
    evidence_dir: Path,
    *,
    accessory_checkpoint_path: Path,
    damage_yolo_checkpoint_path: Path,
    damage_cnn_checkpoint_path: Path,
    expected_accessories: list[str] | None = None,
    expected_category: str | None = None,
    sample_interval_sec: float = 1.0,
    max_frames: int = 30,
    min_blur_variance: float = 25.0,
    conf_threshold: float = 0.25,
) -> VideoAnalysisOutput:
    """Extract keyframes, filter blur/redundancy, and track detections over time."""
    extraction = extract_unboxing_keyframes(
        video_path,
        evidence_dir,
        sample_interval_sec=sample_interval_sec,
        max_frames=max_frames,
        min_blur_variance=min_blur_variance,
    )

    if not extraction.keyframes:
        return VideoAnalysisOutput(
            status="no_sharp_frames",
            duration_sec=extraction.duration_sec,
            fps=extraction.fps,
            sampled_frames=extraction.sampled_frames,
            blurry_frames_skipped=extraction.blurry_frames_skipped,
            redundant_frames_skipped=extraction.redundant_frames_skipped,
            keyframes_saved=0,
            evidence_frames=[],
            object_tracks=[],
            observations=[],
            detected_accessories=[],
            defects=[],
            message=(
                "No sharp keyframes passed blur filtering. Please record a steadier, "
                "better-lit unboxing video."
            ),
        )

    frame_paths = [Path(kf.image_path) for kf in extraction.keyframes]

    acc_out = detect_accessories(
        frame_paths,
        checkpoint_path=accessory_checkpoint_path,
        expected_accessories=expected_accessories or [],
        expected_category=expected_category,
        conf_threshold=conf_threshold,
    )
    dmg_out = detect_visible_damage(
        frame_paths,
        yolo_checkpoint_path=damage_yolo_checkpoint_path,
        cnn_checkpoint_path=damage_cnn_checkpoint_path,
        conf_threshold=conf_threshold,
    )

    models_active = (
        acc_out.status == "predicted" or dmg_out.status == "predicted"
    )
    tracks = _build_object_tracks(
        extraction.keyframes, acc_out.detections, dmg_out.defects
    )
    observations = _build_observations(
        extraction.keyframes,
        acc_out.detections,
        dmg_out.defects,
        models_active=models_active,
    )

    evidence_frames = [
        {
            "filename": kf.filename,
            "timestamp_sec": kf.timestamp_sec,
            "timestamp_label": kf.timestamp_label,
            "blur_score": kf.blur_score,
            "image_path": kf.image_path,
        }
        for kf in extraction.keyframes
    ]

    status = "analyzed" if models_active else "analyzed_frames_only"
    message = (
        f"Extracted {len(extraction.keyframes)} sharp keyframes "
        f"(skipped {extraction.blurry_frames_skipped} blurry, "
        f"{extraction.redundant_frames_skipped} redundant)."
    )
    if models_active:
        message += (
            f" Tracked {len(tracks)} object/defect series across timestamps."
        )
    else:
        message += (
            " Object/defect checkpoints not trained yet; evidence frames saved with timestamps."
        )

    return VideoAnalysisOutput(
        status=status,
        duration_sec=extraction.duration_sec,
        fps=extraction.fps,
        sampled_frames=extraction.sampled_frames,
        blurry_frames_skipped=extraction.blurry_frames_skipped,
        redundant_frames_skipped=extraction.redundant_frames_skipped,
        keyframes_saved=len(extraction.keyframes),
        evidence_frames=evidence_frames,
        object_tracks=tracks,
        observations=observations,
        detected_accessories=acc_out.detected_accessories,
        defects=dmg_out.defects,
        message=message,
    )
