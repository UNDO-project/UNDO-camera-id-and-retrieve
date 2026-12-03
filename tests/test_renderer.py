"""Tests for frame annotation renderer."""

import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from src.identification.renderer import (
    DEFAULT_FONT_PATH,
    FrameRenderer,
    RenderConfig,
)
from src.models.identification import BoundingBox, CameraDetection, CameraMatch


# Colours as they appear in the RGB frame returned by annotate_frame
AMBER = (255, 176, 0)
DARK = (17, 17, 17)
BACKGROUND = (100, 150, 200)  # fill of the test_frame fixture


def _count(region: np.ndarray, color: tuple[int, int, int]) -> int:
    """Number of pixels in a region that are exactly the given colour."""
    return int((region == color).all(axis=-1).sum())


@pytest.fixture
def test_frame():
    """Create a test frame (numpy array)."""
    # Create 640x480 RGB image
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Add some color
    frame[:, :] = (100, 150, 200)  # RGB
    return frame


@pytest.fixture
def test_detection():
    """Create a sample detection."""
    return CameraDetection(
        image_path=None,
        crop_path=None,
        bbox=BoundingBox(x_min=100, y_min=100, x_max=300, y_max=250),
        confidence=0.95,
        label="camera",
        class_id=0,
    )


@pytest.fixture
def test_matches():
    """Create sample matches."""
    return [
        [
            CameraMatch(
                camera_id="axis-m3057",
                score=0.87,
                catalog_image_path=Path("data/images/axis/m3057.jpg"),
                source="Axis Communications",
                record=None,
            )
        ]
    ]


@pytest.fixture
def renderer():
    """Create default renderer."""
    return FrameRenderer()


@pytest.fixture
def minimal_renderer():
    """Create renderer with minimal style."""
    config = RenderConfig(style="minimal")
    return FrameRenderer(config)


class TestRenderConfig:
    """Test suite for RenderConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = RenderConfig()

        assert config.box_color == (0, 176, 255)  # BGR amber
        assert config.box_thickness == 2
        assert config.outline_color == (17, 17, 17)
        assert config.outline_thickness == 1
        assert config.label_bg_color == (0, 176, 255)
        assert config.label_text_color == (17, 17, 17)
        assert config.font_size == 14
        assert config.font_path is None
        assert config.reference_height == 480
        assert config.show_confidence is True
        assert config.show_manufacturer is True
        assert config.style == "detailed"

    def test_hershey_settings_removed(self):
        """The OpenCV font settings no longer exist."""
        config = RenderConfig()

        assert not hasattr(config, "font_scale")
        assert not hasattr(config, "font_thickness")

    def test_custom_config(self):
        """Test custom configuration."""
        config = RenderConfig(
            box_color=(255, 0, 0),  # Red
            box_thickness=3,
            style="minimal",
            show_confidence=False,
        )

        assert config.box_color == (255, 0, 0)
        assert config.box_thickness == 3
        assert config.style == "minimal"
        assert config.show_confidence is False


class TestFrameRenderer:
    """Test suite for FrameRenderer."""

    def test_initialization_default(self):
        """Test renderer initializes with default config."""
        renderer = FrameRenderer()

        assert renderer.config is not None
        assert renderer.config.style == "detailed"

    def test_initialization_custom_config(self):
        """Test renderer initializes with custom config."""
        config = RenderConfig(style="minimal")
        renderer = FrameRenderer(config)

        assert renderer.config.style == "minimal"

    def test_annotate_frame_empty_detections(self, renderer, test_frame):
        """Test annotating frame with no detections."""
        annotated = renderer.annotate_frame(test_frame, [])

        # Should return a frame without errors
        assert annotated.shape == test_frame.shape
        assert isinstance(annotated, np.ndarray)

    def test_annotate_frame_single_detection(
        self, renderer, test_frame, test_detection
    ):
        """Test annotating frame with single detection."""
        annotated = renderer.annotate_frame(test_frame, [test_detection])

        assert annotated.shape == test_frame.shape
        # Frame should be modified (different from input)
        assert not np.array_equal(annotated, test_frame)

    def test_annotate_frame_multiple_detections(self, renderer, test_frame):
        """Test annotating frame with multiple detections."""
        detections = [
            CameraDetection(
                image_path=None,
                crop_path=None,
                bbox=BoundingBox(x_min=50, y_min=50, x_max=150, y_max=150),
                confidence=0.9,
                label="camera",
                class_id=0,
            ),
            CameraDetection(
                image_path=None,
                crop_path=None,
                bbox=BoundingBox(x_min=200, y_min=200, x_max=400, y_max=350),
                confidence=0.85,
                label="camera",
                class_id=0,
            ),
        ]

        annotated = renderer.annotate_frame(test_frame, detections)

        assert annotated.shape == test_frame.shape
        assert not np.array_equal(annotated, test_frame)

    def test_annotate_frame_with_matches(
        self, renderer, test_frame, test_detection, test_matches
    ):
        """Test annotating with matches (full mode)."""
        annotated = renderer.annotate_frame(
            test_frame, [test_detection], matches=test_matches
        )

        assert annotated.shape == test_frame.shape
        # Should have manufacturer label in detailed mode
        assert not np.array_equal(annotated, test_frame)

    def test_annotate_frame_minimal_style(
        self, minimal_renderer, test_frame, test_detection
    ):
        """Test minimal style rendering."""
        annotated = minimal_renderer.annotate_frame(test_frame, [test_detection])

        assert annotated.shape == test_frame.shape

    def test_annotate_frame_no_confidence(self, test_frame, test_detection):
        """Test rendering without confidence labels."""
        config = RenderConfig(show_confidence=False)
        renderer = FrameRenderer(config)

        annotated = renderer.annotate_frame(test_frame, [test_detection])

        assert annotated.shape == test_frame.shape

    def test_annotate_frame_no_manufacturer(
        self, test_frame, test_detection, test_matches
    ):
        """Test rendering without manufacturer labels."""
        config = RenderConfig(show_manufacturer=False)
        renderer = FrameRenderer(config)

        annotated = renderer.annotate_frame(
            test_frame, [test_detection], matches=test_matches
        )

        assert annotated.shape == test_frame.shape

    def test_annotate_frame_edge_cases(self, renderer, test_frame):
        """Test edge case bounding boxes."""
        # Box at frame edges
        edge_detection = CameraDetection(
            image_path=None,
            crop_path=None,
            bbox=BoundingBox(x_min=0, y_min=0, x_max=50, y_max=50),
            confidence=0.8,
            label="camera",
            class_id=0,
        )

        # Should handle without errors
        annotated = renderer.annotate_frame(test_frame, [edge_detection])
        assert annotated.shape == test_frame.shape

    def test_encode_jpeg_default_quality(self, renderer, test_frame):
        """Test JPEG encoding with default quality."""
        jpeg_bytes = renderer.encode_jpeg(test_frame)

        assert isinstance(jpeg_bytes, bytes)
        assert len(jpeg_bytes) > 0
        # Should have JPEG magic bytes
        assert jpeg_bytes[:2] == b"\xff\xd8"

    def test_encode_jpeg_custom_quality(self, renderer, test_frame):
        """Test JPEG encoding with custom quality."""
        high_quality = renderer.encode_jpeg(test_frame, quality=95)
        low_quality = renderer.encode_jpeg(test_frame, quality=50)

        # High quality should produce larger file
        assert len(high_quality) > len(low_quality)

    def test_encode_jpeg_quality_bounds(self, renderer, test_frame):
        """Test JPEG quality is clamped to valid range."""
        # Should clamp to 1-100 range
        jpeg_low = renderer.encode_jpeg(test_frame, quality=0)  # Clamped to 1
        jpeg_high = renderer.encode_jpeg(test_frame, quality=150)  # Clamped to 100

        assert isinstance(jpeg_low, bytes)
        assert isinstance(jpeg_high, bytes)

    def test_encode_jpeg_roundtrip(self, renderer, test_frame):
        """Test encoding and decoding JPEG."""
        jpeg_bytes = renderer.encode_jpeg(test_frame, quality=85)

        # Decode with PIL
        import io

        decoded = Image.open(io.BytesIO(jpeg_bytes))
        decoded_array = np.array(decoded)

        # Should have same dimensions
        assert decoded_array.shape[:2] == test_frame.shape[:2]

    def test_annotate_and_encode(self, renderer, test_frame, test_detection):
        """Test convenience method for annotate + encode."""
        jpeg_bytes = renderer.annotate_and_encode(test_frame, [test_detection])

        assert isinstance(jpeg_bytes, bytes)
        assert len(jpeg_bytes) > 0
        assert jpeg_bytes[:2] == b"\xff\xd8"  # JPEG magic bytes

    def test_annotate_and_encode_with_matches(
        self, renderer, test_frame, test_detection, test_matches
    ):
        """Test annotate_and_encode with matches."""
        jpeg_bytes = renderer.annotate_and_encode(
            test_frame, [test_detection], matches=test_matches, quality=90
        )

        assert isinstance(jpeg_bytes, bytes)
        assert len(jpeg_bytes) > 0


class TestPerformance:
    """Performance tests for renderer."""

    def test_annotate_performance_single_detection(
        self, renderer, test_frame, test_detection
    ):
        """Test annotation performance (should be <5ms)."""
        # Warm up
        renderer.annotate_frame(test_frame, [test_detection])

        # Measure
        start = time.time()
        for _ in range(10):
            renderer.annotate_frame(test_frame, [test_detection])
        elapsed_ms = ((time.time() - start) / 10) * 1000

        # Average should be well under 5ms
        assert elapsed_ms < 5

    def test_annotate_performance_multiple_detections(self, renderer, test_frame):
        """Test annotation performance with 5 detections."""
        detections = [
            CameraDetection(
                image_path=None,
                crop_path=None,
                bbox=BoundingBox(
                    x_min=i * 100, y_min=i * 50, x_max=i * 100 + 100, y_max=i * 50 + 100
                ),
                confidence=0.9,
                label="camera",
                class_id=0,
            )
            for i in range(5)
        ]

        # Warm up
        renderer.annotate_frame(test_frame, detections)

        # Measure
        start = time.time()
        for _ in range(10):
            renderer.annotate_frame(test_frame, detections)
        elapsed_ms = ((time.time() - start) / 10) * 1000

        # Should still be fast with multiple detections
        assert elapsed_ms < 10  # Generous threshold for 5 detections

    def test_encode_performance(self, renderer, test_frame):
        """Test JPEG encoding performance."""
        # Warm up
        renderer.encode_jpeg(test_frame)

        # Measure
        start = time.time()
        for _ in range(10):
            renderer.encode_jpeg(test_frame)
        elapsed_ms = ((time.time() - start) / 10) * 1000

        # Encoding should be fast
        assert elapsed_ms < 10


class TestColorConversions:
    """Test color space handling."""

    def test_rgb_input(self, renderer):
        """Test with RGB input (common from PIL)."""
        rgb_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb_frame[:, :] = (255, 0, 0)  # Red in RGB

        detection = CameraDetection(
            image_path=None,
            crop_path=None,
            bbox=BoundingBox(x_min=100, y_min=100, x_max=200, y_max=200),
            confidence=0.9,
            label="camera",
            class_id=0,
        )

        annotated = renderer.annotate_frame(rgb_frame, [detection])

        # Should return RGB frame
        assert annotated.shape == rgb_frame.shape
        # Red channel should still be highest (after annotation)
        assert np.mean(annotated[:, :, 0]) > np.mean(annotated[:, :, 1])

    def test_grayscale_handling(self, renderer):
        """Test that renderer works with color frames only."""
        # Renderer expects 3-channel images
        gray_frame = np.zeros((480, 640), dtype=np.uint8)
        detection = CameraDetection(
            image_path=None,
            crop_path=None,
            bbox=BoundingBox(x_min=100, y_min=100, x_max=200, y_max=200),
            confidence=0.9,
            label="camera",
            class_id=0,
        )

        # Should handle gracefully (may not annotate perfectly, but shouldn't crash)
        # In production, frames should always be RGB
        try:
            renderer.annotate_frame(gray_frame, [detection])
        except Exception:
            # Expected - renderer is designed for RGB frames
            pass


class TestLabelScaling:
    """Test suite for resolution-aware label and box scaling."""

    def test_scale_factor_at_or_below_reference_is_one(self):
        """Frames at or below the reference height are not scaled."""
        renderer = FrameRenderer()
        assert renderer._scale_factor(np.zeros((480, 640, 3), np.uint8)) == 1.0
        assert renderer._scale_factor(np.zeros((240, 320, 3), np.uint8)) == 1.0

    def test_scale_factor_grows_with_height(self):
        """A 1080p frame scales by 1080/480."""
        renderer = FrameRenderer()
        factor = renderer._scale_factor(np.zeros((1080, 1920, 3), np.uint8))
        assert factor == pytest.approx(2.25)

    def test_scale_factor_respects_custom_reference(self):
        """Custom reference_height changes the factor."""
        renderer = FrameRenderer(RenderConfig(reference_height=1080))
        assert renderer._scale_factor(np.zeros((1080, 1920, 3), np.uint8)) == 1.0

    def test_larger_frame_draws_larger_text(self, test_detection):
        """Font size and box thickness scale up on a tall frame."""
        renderer = FrameRenderer()
        frame = np.zeros((1080, 1920, 3), np.uint8)

        with patch.object(renderer, "_get_font", wraps=renderer._get_font) as get_font:
            annotated = renderer.annotate_frame(frame, [test_detection])

        # Font: round(14 * 2.25) == 32
        assert {call.args[0] for call in get_font.call_args_list} == {32}
        # Box: round(2 * 2.25) == 4 px straddling x_min == 100, 2 px of
        # outline on each side, nothing beyond.
        row = annotated[175]
        assert (row[98:102] == AMBER).all()
        assert (row[96:98] == DARK).all()
        assert (row[102:104] == DARK).all()
        assert (row[95] == 0).all()
        assert (row[104] == 0).all()

    def test_reference_frame_draws_unscaled_text(self, test_frame, test_detection):
        """A 480p frame keeps the configured sizes exactly."""
        renderer = FrameRenderer()

        with patch.object(renderer, "_get_font", wraps=renderer._get_font) as get_font:
            annotated = renderer.annotate_frame(test_frame, [test_detection])

        assert {call.args[0] for call in get_font.call_args_list} == {14}
        row = annotated[175]
        assert (row[99:101] == AMBER).all()
        assert (row[98] == DARK).all()
        assert (row[101] == DARK).all()
        assert (row[97] == BACKGROUND).all()
        assert (row[102] == BACKGROUND).all()


class TestLabelRendering:
    """Test suite for font-rendered labels and the box palette."""

    # Label of test_detection on a 480p frame: 12 characters of 8 px plus
    # 6 px padding each side, one 20 px line plus 2 px padding top and bottom,
    # sitting on the box line (1 px above y_min == 100, 1 px left of x_min).
    LABEL = (slice(75, 99), slice(99, 207))

    def test_bundled_font_loads(self):
        """The bundled font and its licence ship with the package."""
        assert DEFAULT_FONT_PATH.is_file()
        assert (DEFAULT_FONT_PATH.parent / "OFL.txt").is_file()
        assert ImageFont.truetype(str(DEFAULT_FONT_PATH), 14).getname() == (
            "Geist Mono",
            "Medium",
        )

    def test_label_drawn_with_palette(self, renderer, test_frame, test_detection):
        """The label is an amber block with dark, anti-aliased text."""
        annotated = renderer.annotate_frame(test_frame, [test_detection])
        label = annotated[self.LABEL]

        assert _count(label, BACKGROUND) == 0
        assert _count(label, AMBER) > label.shape[0] * label.shape[1] / 2
        assert _count(label, DARK) > 0
        # Anti-aliasing leaves shades between the text and its background
        assert len(np.unique(label.reshape(-1, 3), axis=0)) > 2

    def test_pixels_away_from_annotations_untouched(
        self, renderer, test_frame, test_detection
    ):
        """Only the box line and the label change."""
        annotated = renderer.annotate_frame(test_frame, [test_detection])

        assert (annotated[:74] == BACKGROUND).all()  # above the label
        assert (annotated[253:] == BACKGROUND).all()  # below the box
        assert (annotated[:, :98] == BACKGROUND).all()  # left of the box
        assert (annotated[:, 303:] == BACKGROUND).all()  # right of the box
        assert (annotated[102:248, 102:298] == BACKGROUND).all()  # inside the box

    def test_label_without_background(self, test_frame, test_detection):
        """With label_background off, only the text is drawn."""
        renderer = FrameRenderer(RenderConfig(label_background=False))
        annotated = renderer.annotate_frame(test_frame, [test_detection])
        label = annotated[75:98, 102:207]  # clear of the box line

        assert _count(label, AMBER) == 0
        assert _count(label, DARK) > 0
        assert _count(label, BACKGROUND) > 0

    def test_label_width_steady_across_confidences(self, renderer):
        """Monospace digits keep the label width fixed as the score changes."""
        assert (
            renderer._text_mask(14, "camera 87.3%").shape
            == renderer._text_mask(14, "camera 91.1%").shape
            == (20, 96)
        )

    def test_label_at_top_edge_stays_in_frame(self, renderer, test_frame):
        """A box touching the top edge gets its label inside the frame."""
        detection = CameraDetection(
            bbox=BoundingBox(x_min=0, y_min=0, x_max=200, y_max=150),
            confidence=0.8,
            label="camera",
        )
        annotated = renderer.annotate_frame(test_frame, [detection])
        label = annotated[0:24, 0:108]

        # Background and text moved together
        assert (label[1, 1] == AMBER).all()
        assert _count(label, BACKGROUND) == 0
        assert _count(label, DARK) > 0

    def test_label_at_bottom_right_edge_stays_in_frame(
        self, renderer, test_frame, test_matches
    ):
        """A match label below a box at the bottom-right corner is pulled in."""
        detection = CameraDetection(
            bbox=BoundingBox(x_min=500, y_min=400, x_max=640, y_max=480),
            confidence=0.8,
            label="camera",
        )
        annotated = renderer.annotate_frame(
            test_frame, [detection], matches=test_matches
        )
        # "Axis Communications (87.0%)": 27 characters -> 27 * 8 + 12 == 228 px
        label = annotated[456:480, 412:640]

        assert (label[1, 1] == AMBER).all()
        assert _count(label, BACKGROUND) == 0
        assert _count(label, DARK) > 0

    def test_label_wider_than_frame_does_not_fail(self, test_detection):
        """Text that cannot fit is clipped instead of raising."""
        renderer = FrameRenderer()
        frame = np.zeros((40, 60, 3), np.uint8)

        annotated = renderer.annotate_frame(frame, [test_detection])

        assert annotated.shape == frame.shape

    def test_outline_disabled(self, test_frame, test_detection):
        """outline_thickness=0 draws the box alone, with no contrast line."""
        renderer = FrameRenderer(
            RenderConfig(outline_thickness=0, show_confidence=False)
        )
        annotated = renderer.annotate_frame(test_frame, [test_detection])

        assert _count(annotated, DARK) == 0
        assert (annotated[175, 99:101] == AMBER).all()
        assert (annotated[175, 98] == BACKGROUND).all()

    def test_box_has_square_corners(self, renderer, test_frame, test_detection):
        """The outermost corner pixel of the box belongs to the contrast line."""
        annotated = renderer.annotate_frame(test_frame, [test_detection])

        # Bottom-right corner: box line covers 299..300, outline 301
        assert (annotated[251, 301] == DARK).all()
        assert (annotated[250, 300] == AMBER).all()

    def test_font_loaded_once_per_size(self, test_frame, test_detection):
        """Frames of the same height reuse the loaded font."""
        renderer = FrameRenderer()

        with patch(
            "src.identification.renderer.ImageFont.truetype",
            wraps=ImageFont.truetype,
        ) as truetype:
            renderer.annotate_frame(test_frame, [test_detection])
            renderer.annotate_frame(test_frame, [test_detection])

        truetype.assert_called_once_with(str(DEFAULT_FONT_PATH), 14)

    def test_characters_rasterised_once(self, test_frame, test_detection):
        """Each character is rasterised on first use and then reused."""
        renderer = FrameRenderer()

        with patch(
            "src.identification.renderer.ImageDraw.Draw", wraps=ImageDraw.Draw
        ) as draw:
            renderer.annotate_frame(test_frame, [test_detection])  # "camera 95.0%"
            first = draw.call_count
            renderer.annotate_frame(test_frame, [test_detection])

        assert first == len(set("camera 95.0%"))
        assert draw.call_count == first

    def test_missing_font_falls_back_with_one_warning(
        self, tmp_path, test_frame, test_detection
    ):
        """An unreadable font file degrades to Pillow's default font."""
        renderer = FrameRenderer(RenderConfig(font_path=tmp_path / "missing.ttf"))
        tall_frame = np.zeros((1080, 1920, 3), np.uint8)

        with patch("src.identification.renderer.logger") as logger:
            annotated = renderer.annotate_frame(test_frame, [test_detection])
            renderer.annotate_frame(tall_frame, [test_detection])  # second size

        logger.warning.assert_called_once()
        assert "missing.ttf" in logger.warning.call_args.args[0]
        assert _count(annotated[70:99, 99:300], DARK) > 0

    def test_custom_font_path(self, tmp_path, test_frame, test_detection):
        """font_path overrides the bundled font."""
        custom = tmp_path / "custom.ttf"
        custom.write_bytes(DEFAULT_FONT_PATH.read_bytes())
        renderer = FrameRenderer(RenderConfig(font_path=custom))

        with patch(
            "src.identification.renderer.ImageFont.truetype",
            wraps=ImageFont.truetype,
        ) as truetype:
            renderer.annotate_frame(test_frame, [test_detection])

        truetype.assert_called_once_with(str(custom), 14)
