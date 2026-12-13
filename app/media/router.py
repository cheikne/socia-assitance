import io
import uuid
from pathlib import Path

import pillow_heif
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from PIL import Image
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_user
from app.core.config import get_settings
from app.core.database import get_db
from app.media.models import MediaAsset
from app.media.schemas import MediaAssetResponse
from app.users.models import User

router = APIRouter(prefix="/media", tags=["media"])
settings = get_settings()
pillow_heif.register_heif_opener()

# Client-supplied Content-Type, not sniffed from file bytes — acceptable
# here since uploads are authenticated and single-user, not a public
# endpoint; revisit if that ever changes.
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
# iOS photo library defaults to HEIC — not accepted by Meta's Graph API, so
# it's transcoded to JPEG on upload rather than stored as-is.
HEIC_IMAGE_TYPES = {"image/heic", "image/heif"}
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/quicktime"}


def _storage_dir() -> Path:
    path = Path(settings.media_storage_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _asset_url(asset: MediaAsset) -> str | None:
    """Path under the `/media-files` static mount (see app/main.py) — the
    frontend prefixes this with its own API base URL; Phase 4's publish
    flow prefixes it with `settings.public_base_url` to hand Meta an
    absolute URL it can fetch."""
    if asset.storage_path is None:
        return None
    return f"/media-files/{Path(asset.storage_path).name}"


def _to_response(asset: MediaAsset) -> MediaAssetResponse:
    data = MediaAssetResponse.model_validate(asset)
    data.url = _asset_url(asset)
    return data


@router.post("", response_model=MediaAssetResponse, status_code=status.HTTP_201_CREATED)
async def upload_media(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MediaAssetResponse:
    is_heic = file.content_type in HEIC_IMAGE_TYPES
    if file.content_type in ALLOWED_IMAGE_TYPES or is_heic:
        media_type = "image"
    elif file.content_type in ALLOWED_VIDEO_TYPES:
        media_type = "video"
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {file.content_type}",
        )

    raw = await file.read()
    if is_heic:
        try:
            image = Image.open(io.BytesIO(raw))
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, "JPEG", quality=92)
            raw = buffer.getvalue()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Couldn't process this image.",
            ) from exc
        extension = ".jpg"
    else:
        extension = Path(file.filename or "").suffix

    filename = f"{uuid.uuid4()}{extension}"
    destination = _storage_dir() / filename
    destination.write_bytes(raw)

    asset = MediaAsset(
        user_id=current_user.id,
        media_type=media_type,
        storage_path=str(destination),
        original_filename=file.filename,
        status="draft",
    )
    db.add(asset)
    db.commit()
    db.refresh(asset)
    return _to_response(asset)


@router.get("", response_model=list[MediaAssetResponse])
def list_media(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[MediaAssetResponse]:
    assets = (
        db.query(MediaAsset)
        .filter(MediaAsset.user_id == current_user.id)
        .order_by(MediaAsset.created_at.desc())
        .all()
    )
    return [_to_response(asset) for asset in assets]


@router.delete("/{media_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_media(
    media_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    asset = (
        db.query(MediaAsset)
        .filter(MediaAsset.id == media_id, MediaAsset.user_id == current_user.id)
        .first()
    )
    if asset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Media asset not found"
        )

    if asset.storage_path:
        Path(asset.storage_path).unlink(missing_ok=True)

    db.delete(asset)
    db.commit()
