"""Tests for the API settings in ``src.api.config``."""

import importlib.util
import os
from types import ModuleType

import dotenv
import pytest

from src.api import config as api_config
from src.api.config import APISettings, VideoStreamSettings, VideoUploadSettings

API_PREFIXES = ("CIDAR_API_", "CIDAR_VIDEO_", "CIDAR_STREAM_")


@pytest.fixture
def clean_api_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every API setting from the environment for one test.

    The developer's ``.env`` is loaded into ``os.environ`` on import, so
    default values can only be asserted with those entries removed.
    """
    for name in list(os.environ):
        if name.upper().startswith(API_PREFIXES):
            monkeypatch.delenv(name)


def _import_fresh_config() -> ModuleType:
    """Execute ``src/api/config.py`` again as a separate module.

    ``importlib.reload`` would replace the settings objects that the routes
    already hold; a private copy leaves the real module untouched.
    """
    spec = importlib.util.spec_from_file_location(
        "api_config_under_test", api_config.__file__
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestDotenvLoading:
    """``.env`` must be read before the settings objects are created."""

    def test_dotenv_is_loaded_before_settings_are_built(
        self, clean_api_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A value that only ``.env`` provides reaches all three objects."""

        def fake_load_dotenv(*args: object, **kwargs: object) -> bool:
            monkeypatch.setenv("CIDAR_API_MAX_UPLOAD_SIZE_MB", "25")
            monkeypatch.setenv("CIDAR_VIDEO_MAX_UPLOAD_SIZE_MB", "2048")
            monkeypatch.setenv("CIDAR_STREAM_MAX_CONNECTIONS", "9")
            return True

        monkeypatch.setattr(dotenv, "load_dotenv", fake_load_dotenv)

        module = _import_fresh_config()

        assert module.settings.max_upload_size_mb == 25
        assert module.video_settings.max_upload_size_mb == 2048
        assert module.stream_settings.max_connections == 9

    def test_real_environment_wins_over_dotenv(
        self, clean_api_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A variable that is already set is not replaced by ``.env``."""
        monkeypatch.setenv("CIDAR_VIDEO_MAX_UPLOAD_SIZE_MB", "750")

        def fake_load_dotenv(*args: object, **kwargs: object) -> bool:
            # Same rule as the real load_dotenv: existing variables are kept.
            os.environ.setdefault("CIDAR_VIDEO_MAX_UPLOAD_SIZE_MB", "2048")
            return True

        monkeypatch.setattr(dotenv, "load_dotenv", fake_load_dotenv)

        module = _import_fresh_config()

        assert module.video_settings.max_upload_size_mb == 750


class TestAPISettings:
    """Defaults and overrides of the three settings classes."""

    def test_defaults(self, clean_api_env: None) -> None:
        """Documented defaults hold when nothing is set."""
        api = APISettings()
        video = VideoUploadSettings()
        stream = VideoStreamSettings()

        assert api.max_upload_size_mb == 10
        assert api.port == 8000
        assert video.max_upload_size_mb == 500
        assert video.max_duration_minutes == 30
        assert video.allowed_extensions == [".mp4", ".avi", ".mov", ".webm"]
        assert video.task_retention_minutes == 15
        assert stream.max_connections == 5

    def test_api_env_override(
        self, clean_api_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``CIDAR_API_`` variables override the API settings."""
        monkeypatch.setenv("CIDAR_API_MAX_UPLOAD_SIZE_MB", "20")

        assert APISettings().max_upload_size_mb == 20

    def test_video_env_override(
        self, clean_api_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``CIDAR_VIDEO_`` variables override the video settings."""
        monkeypatch.setenv("CIDAR_VIDEO_MAX_UPLOAD_SIZE_MB", "2048")
        monkeypatch.setenv("CIDAR_VIDEO_MAX_DURATION_MINUTES", "120")

        video = VideoUploadSettings()

        assert video.max_upload_size_mb == 2048
        assert video.max_duration_minutes == 120

    def test_stream_env_override(
        self, clean_api_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``CIDAR_STREAM_`` variables override the stream settings."""
        monkeypatch.setenv("CIDAR_STREAM_MAX_CONNECTIONS", "2")

        assert VideoStreamSettings().max_connections == 2
