"""API configuration settings."""

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# The settings below are created when this module is imported, and
# ``src.api.main`` imports it before ``src.config``. Load ``.env`` here as
# well, otherwise CIDAR_API_*, CIDAR_VIDEO_* and CIDAR_STREAM_* entries in
# ``.env`` are read too late to take effect. ``load_dotenv`` never overrides
# variables that are already set, so shell and Docker values keep priority.
load_dotenv()


class APISettings(BaseSettings):
    """API configuration settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="CIDAR_API_",
        case_sensitive=False,
    )

    # API Server Settings
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False
    workers: int = 1

    # CORS Settings
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:5173"]

    # File Upload Settings
    max_upload_size_mb: int = 10
    allowed_extensions: list[str] = [".jpg", ".jpeg", ".png"]

    # Rate Limiting
    rate_limit_per_minute: int = 60

    # Logging
    log_level: str = "INFO"

    # Static file serving paths
    static_file_paths: list[str] = ["/api/v1/images/", "/api/v1/datasheets/"]


class VideoUploadSettings(BaseSettings):
    """Video upload configuration settings."""

    model_config = SettingsConfigDict(
        env_prefix="CIDAR_VIDEO_",
        case_sensitive=False,
    )

    # File size limits
    max_upload_size_mb: int = 500
    max_duration_minutes: int = 30

    # Allowed video formats and codecs
    allowed_extensions: list[str] = [".mp4", ".avi", ".mov", ".webm"]
    allowed_mime_types: list[str] = [
        "video/mp4",
        "video/x-msvideo",
        "video/quicktime",
        "video/webm",
    ]
    allowed_codecs: list[str] = ["h264", "h265", "hevc", "vp8", "vp9", "avc1", "hvc1"]

    # Processing defaults
    default_target_fps: int = 15
    max_target_fps: int = 30
    min_target_fps: int = 1
    default_output_format: str = "mp4"
    high_quality_codec: str = "avc1"  # fourcc used when high_quality is requested

    # Task management (zero retention: see src/api/tasks/cleanup.py)
    task_retention_minutes: int = 15  # keep a finished task + output this long
    cleanup_interval_seconds: int = 60  # how often the sweeper runs


class VideoStreamSettings(BaseSettings):
    """Video streaming WebSocket configuration settings."""

    model_config = SettingsConfigDict(
        env_prefix="CIDAR_STREAM_",
        case_sensitive=False,
    )

    # Connection limits
    max_connections: int = 5

    # FPS settings
    max_fps: int = 30
    default_fps: int = 15

    # Timeout settings
    frame_timeout_seconds: float = 5.0
    connection_timeout_seconds: int = 30

    # Buffer settings
    input_buffer_size: int = 10
    output_buffer_size: int = 10

    # Frame settings
    jpeg_quality: int = 85
    max_frame_size_mb: float = 5.0


settings = APISettings()
video_settings = VideoUploadSettings()
stream_settings = VideoStreamSettings()
