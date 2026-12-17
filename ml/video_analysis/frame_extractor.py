"""OpenCV video keyframe extraction with blur filtering and dHash deduplication."""

from dataclasses import asdict, dataclass
from pathlib import Path
import cv2
from PIL import Image

from ml.datasets.deduplication import compute_dhash, hamming_distance


@dataclass(frozen=True)
class ExtractedKeyframe:
    """Metadata and saved path for one sharp, non-redundant video frame."""

    frame_index: int
    timestamp_sec: float
    timestamp_label: str
    blur_score: float
    dhash: str
    image_path: str
    filename: str

    def to_dict(self) -> dict[str, object]:
        """Serialize extracted frame metadata."""
        return asdict(self)


@dataclass(frozen=True)
class FrameExtractionResult:
    """Summary of sampled, filtered, and saved video evidence frames."""

    duration_sec: float
    fps: float
    total_video_frames: int
    sampled_frames: int
    blurry_frames_skipped: int
    redundant_frames_skipped: int
    keyframes: list[ExtractedKeyframe]

    def to_dict(self) -> dict[str, object]:
        """Serialize extraction summary."""
        return {
            "duration_sec": self.duration_sec,
            "fps": self.fps,
            "total_video_frames": self.total_video_frames,
            "sampled_frames": self.sampled_frames,
            "blurry_frames_skipped": self.blurry_frames_skipped,
            "redundant_frames_skipped": self.redundant_frames_skipped,
            "keyframes": [frame.to_dict() for frame in self.keyframes],
        }


def format_timestamp(seconds: float) -> str:
    """Format elapsed seconds as MM:SS for UI timelines."""
    total_sec = max(0, int(round(seconds)))
    minutes, secs = divmod(total_sec, 60)
    return f"{minutes:02d}:{secs:02d}"


def compute_blur_variance(bgr_frame) -> float:
    """Measure frame sharpness using variance of the grayscale Laplacian."""
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_unboxing_keyframes(
    video_path: Path,
    evidence_dir: Path,
    *,
    sample_interval_sec: float = 1.0,
    max_frames: int = 30,
    min_blur_variance: float = 25.0,
    max_hamming_distance: int = 4,
) -> FrameExtractionResult:
    """Extract sharp, non-redundant keyframes at regular intervals and save JPEGs."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file: {video_path.name}")

    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if raw_fps > 0.1 else 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = round(total_frames / fps, 2) if total_frames > 0 else 0.0

        step_frames = max(1, int(round(fps * max(0.2, sample_interval_sec))))
        evidence_dir.mkdir(parents=True, exist_ok=True)

        sampled_count = 0
        blurry_skipped = 0
        redundant_skipped = 0
        kept_hashes: list[int] = []
        keyframes: list[ExtractedKeyframe] = []

        frame_idx = 0
        while len(keyframes) < max_frames:
            ok, bgr_frame = cap.read()
            if not ok:
                break

            if frame_idx % step_frames != 0:
                frame_idx += 1
                continue

            sampled_count += 1
            timestamp_sec = round(frame_idx / fps, 2)
            blur_score = round(compute_blur_variance(bgr_frame), 2)

            if blur_score < min_blur_variance:
                blurry_skipped += 1
                frame_idx += 1
                continue

            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)
            dhash_int = compute_dhash(pil_img)

            if any(
                hamming_distance(dhash_int, prev_hash) <= max_hamming_distance
                for prev_hash in kept_hashes
            ):
                redundant_skipped += 1
                frame_idx += 1
                continue

            kept_hashes.append(dhash_int)
            ts_label = format_timestamp(timestamp_sec)
            filename = f"frame_{len(keyframes) + 1:03d}_{ts_label.replace(':', 'm')}s.jpg"
            out_path = evidence_dir / filename
            cv2.imwrite(str(out_path), bgr_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

            keyframes.append(
                ExtractedKeyframe(
                    frame_index=frame_idx,
                    timestamp_sec=timestamp_sec,
                    timestamp_label=ts_label,
                    blur_score=blur_score,
                    dhash=f"{dhash_int:016x}",
                    image_path=str(out_path),
                    filename=filename,
                )
            )
            frame_idx += 1

        if duration_sec == 0.0 and frame_idx > 0:
            duration_sec = round(frame_idx / fps, 2)

        return FrameExtractionResult(
            duration_sec=duration_sec,
            fps=round(fps, 2),
            total_video_frames=max(total_frames, frame_idx),
            sampled_frames=sampled_count,
            blurry_frames_skipped=blurry_skipped,
            redundant_frames_skipped=redundant_skipped,
            keyframes=keyframes,
        )
    finally:
        cap.release()
