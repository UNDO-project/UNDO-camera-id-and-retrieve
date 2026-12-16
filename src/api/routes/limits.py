"""Upload limit endpoint."""

from fastapi import APIRouter

from src.api.config import settings, video_settings
from src.api.models.responses import ImageLimits, UploadLimitsResponse, VideoLimits

router = APIRouter()


@router.get("/upload-limits", response_model=UploadLimitsResponse)
async def get_upload_limits() -> UploadLimitsResponse:
    r"""Report the active upload limits for images and videos.

    Clients read the limits here instead of hardcoding them, so a changed
    ``CIDAR_API_MAX_UPLOAD_SIZE_MB`` or ``CIDAR_VIDEO_MAX_UPLOAD_SIZE_MB``
    reaches them without a release.

    :return: Limits for image and video uploads

    Example:
        ```bash
        curl http://localhost:8000/api/v1/upload-limits
        ```
    """
    return UploadLimitsResponse(
        image=ImageLimits(max_upload_size_mb=settings.max_upload_size_mb),
        video=VideoLimits(
            max_upload_size_mb=video_settings.max_upload_size_mb,
            max_duration_minutes=video_settings.max_duration_minutes,
            allowed_extensions=video_settings.allowed_extensions,
            allowed_mime_types=video_settings.allowed_mime_types,
        ),
    )
