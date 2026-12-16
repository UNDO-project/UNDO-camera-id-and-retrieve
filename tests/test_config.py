"""Tests for configuration management."""

import os

import pytest

from src.config import scraper, paths, axis, hikvision, matching
from src.config.scraper import ScraperSettings
from src.config.paths import PathSettings
from src.config.matching import MatchingSettings


class TestScraperSettings:
    """Test scraper configuration."""

    def test_default_values(self):
        """Test default scraper settings."""
        assert scraper.min_request_delay == 2.0
        assert scraper.max_request_delay == 5.0
        assert "Mozilla" in scraper.user_agent

    def test_default_headers_structure(self):
        """Test default headers are properly constructed."""
        headers = scraper.default_headers
        assert "User-Agent" in headers
        assert "Accept" in headers
        assert headers["DNT"] == "1"

    def test_env_override(self, monkeypatch):
        """Test environment variable overrides."""
        monkeypatch.setenv("CIDAR_SCRAPER_MIN_REQUEST_DELAY", "10.0")
        monkeypatch.setenv("CIDAR_SCRAPER_MAX_REQUEST_DELAY", "20.0")

        settings = ScraperSettings()
        assert settings.min_request_delay == 10.0
        assert settings.max_request_delay == 20.0


class TestPathSettings:
    """Test path configuration."""

    def test_computed_paths(self):
        """Test path settings computed fields."""
        assert paths.data_dir == paths.project_root / "data"
        assert paths.images_dir == paths.data_dir / "images"
        assert paths.pdfs_dir == paths.data_dir / "pdfs"
        assert paths.output_dir == paths.project_root / "output"
        assert paths.models_dir == paths.project_root / "model_weights"

    def test_yolo_weights_path(self):
        """Test YOLO weights path construction."""
        expected = paths.models_dir / "yolov8_camera.pt"
        assert paths.yolo_camera_weights_default == expected

    def test_project_root_is_absolute(self):
        """Test project root is resolved to absolute path."""
        assert paths.project_root.is_absolute()

    def test_ensure_directories_exist(self, tmp_path, monkeypatch):
        """Test directory creation."""
        monkeypatch.setenv("CIDAR_PATH_PROJECT_ROOT", str(tmp_path))

        settings = PathSettings()
        settings.ensure_directories_exist()

        assert settings.data_dir.exists()
        assert settings.images_dir.exists()
        assert settings.pdfs_dir.exists()
        assert settings.output_dir.exists()
        assert settings.models_dir.exists()


class TestVendorSettings:
    """Test vendor configuration."""

    def test_axis_urls(self):
        """Test Axis URL construction."""
        assert axis.base_url == "https://www.axis.com"
        assert axis.products_url == "https://www.axis.com/products/network-cameras"

    def test_hikvision_urls(self):
        """Test HikVision URL construction."""
        assert hikvision.base_url == "https://www.hikvision.com"
        assert hikvision.region == "europe"
        assert "europe" in hikvision.ip_products_url
        assert "IP-Products" in hikvision.ip_products_url
        assert "traffic-cameras" in hikvision.its_products_url

    def test_hikvision_pagination_settings(self):
        """Test HikVision pagination settings."""
        assert hikvision.page_load_timeout == 30000
        assert hikvision.products_per_page == 12


class TestMatchingSettings:
    """Test matching/retrieval configuration."""

    def test_default_values(self, monkeypatch):
        """Test default matching settings preserve documented defaults.

        The developer's ``.env`` is loaded into the environment on import,
        so the defaults are checked on a fresh object with every
        ``CIDAR_MATCH_`` variable removed.
        """
        for name in list(os.environ):
            if name.upper().startswith("CIDAR_MATCH_"):
                monkeypatch.delenv(name)

        settings = MatchingSettings()
        assert settings.crop_margin == 0.05
        assert settings.detection_confidence == 0.25
        assert settings.augment_enabled is False
        assert settings.augment_k == 4
        assert settings.mean_center is False

    def test_settings_object_is_exported(self):
        """The package exposes a ready MatchingSettings instance."""
        assert isinstance(matching, MatchingSettings)

    def test_env_override(self, monkeypatch):
        """Test environment variable overrides with CIDAR_MATCH_ prefix."""
        monkeypatch.setenv("CIDAR_MATCH_CROP_MARGIN", "0.1")
        monkeypatch.setenv("CIDAR_MATCH_DETECTION_CONFIDENCE", "0.4")
        monkeypatch.setenv("CIDAR_MATCH_AUGMENT_ENABLED", "true")
        monkeypatch.setenv("CIDAR_MATCH_AUGMENT_K", "8")
        monkeypatch.setenv("CIDAR_MATCH_MEAN_CENTER", "true")

        settings = MatchingSettings()
        assert settings.crop_margin == 0.1
        assert settings.detection_confidence == 0.4
        assert settings.augment_enabled is True
        assert settings.augment_k == 8
        assert settings.mean_center is True

    @pytest.mark.parametrize("value", [0.0, 0.4, 1.0])
    def test_detection_confidence_accepts_zero_to_one(self, value):
        """Test detection confidence accepts the whole 0-1 range."""
        settings = MatchingSettings(detection_confidence=value)
        assert settings.detection_confidence == value

    @pytest.mark.parametrize("value", [-0.01, 1.01, 40])
    def test_detection_confidence_out_of_range_rejected(self, value):
        """Test detection confidence must be a fraction, not a percentage."""
        with pytest.raises(ValueError):
            MatchingSettings(detection_confidence=value)

    def test_negative_crop_margin_rejected(self):
        """Test crop margin must be non-negative."""
        with pytest.raises(ValueError):
            MatchingSettings(crop_margin=-0.1)

    def test_augment_k_bounds(self):
        """Test augment_k is capped to 1..8."""
        with pytest.raises(ValueError):
            MatchingSettings(augment_k=0)
        with pytest.raises(ValueError):
            MatchingSettings(augment_k=9)


class TestConstants:
    """Test static constants."""

    def test_hikvision_selectors_exist(self):
        """Test HikVision CSS selectors are defined."""
        from src.config import HIKVISION_SELECTORS

        assert "search_list" in HIKVISION_SELECTORS
        assert "product_link" in HIKVISION_SELECTORS
        assert "pagination" in HIKVISION_SELECTORS

    def test_hikvision_subcategories_exist(self):
        """Test HikVision subcategories are defined."""
        from src.config import HIKVISION_IP_SUBCATEGORIES

        assert "Network Cameras" in HIKVISION_IP_SUBCATEGORIES
        assert "PTZ Cameras" in HIKVISION_IP_SUBCATEGORIES
