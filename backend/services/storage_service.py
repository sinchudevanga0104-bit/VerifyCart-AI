"""Validated file upload handling with strict MIME and size enforcement."""

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
from fastapi import HTTPException, UploadFile, status

from backend.config import get_settings

ORDER_ALLOWED_TYPES: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "application/pdf": ".pdf",
}

IMAGE_ALLOWED_TYPES: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}

VIDEO_ALLOWED_TYPES: dict[str, str] = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
}

_CHUNK_SIZE = 1024 * 1024  # 1 MB streaming read cap


@dataclass(frozen=True)
class SavedUpload:
    """Metadata describing a persisted upload on disk."""

    relative_path: str
    original_filename: str
    content_type: str
    file_size: int


async def save_validated_upload(
    upload: UploadFile,
    *,
    user_id: int,
    bucket: str,
    allowed_types: dict[str, str],
    max_size_bytes: int,
) -> SavedUpload:
    """Validate MIME type and stream-write upload while enforcing byte limits."""
    content_type = (upload.content_type or "").lower().strip()
    if content_type not in allowed_types:
        allowed_list = ", ".join(sorted(allowed_types.keys()))
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file type '{content_type or 'unknown'}'. "
                f"Allowed types: {allowed_list}."
            ),
        )

    settings = get_settings()
    base_dir = Path(settings.upload_dir).resolve()
    target_dir = base_dir / f"user_{user_id}" / bucket
    target_dir.mkdir(parents=True, exist_ok=True)

    extension = allowed_types[content_type]
    stored_name = f"{uuid4().hex}{extension}"
    target_path = target_dir / stored_name

    total_bytes = 0
    try:
        with target_path.open("wb") as handle:
            while True:
                chunk = await upload.read(_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_size_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=(
                            f"File '{upload.filename or stored_name}' exceeds the "
                            f"{max_size_bytes // (1024 * 1024)} MB upload limit."
                        ),
                    )
                handle.write(chunk)
    except HTTPException:
        target_path.unlink(missing_ok=True)
        raise
    except Exception:
        target_path.unlink(missing_ok=True)
        raise

    if total_bytes == 0:
        target_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded file '{upload.filename or stored_name}' is empty.",
        )

    relative_path = str(target_path.relative_to(base_dir))
    return SavedUpload(
        relative_path=relative_path,
        original_filename=Path(upload.filename or stored_name).name[:255],
        content_type=content_type,
        file_size=total_bytes,
    )
