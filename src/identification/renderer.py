"""Frame annotation renderer for video streaming.

This module provides utilities for drawing detection bounding boxes and labels
on video frames before returning them to clients. Boxes are drawn with OpenCV;
label text comes from a bundled TrueType font (Geist Mono), rasterised with
Pillow one character at a time and cached, then blended in with NumPy.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from loguru import logger
from PIL import Image, ImageDraw, ImageFont

from src.models.identification import CameraDetection, CameraMatch

#: Font bundled with the package (SIL OFL 1.1, licence next to the file).
DEFAULT_FONT_PATH = Path(__file__).parent / "assets" / "GeistMono-Medium.ttf"


@dataclass
class RenderConfig:
    r"""Configuration for frame rendering.

    Sizes (``box_thickness``, ``outline_thickness``, ``font_size``) are defined
    for a frame of ``reference_height`` pixels and scaled up proportionally
    for taller frames so labels stay legible at 1080p and above. Frames at or
    below the reference height are drawn with the values as given.

    Colours are BGR tuples.

    :param box_color: Colour of the bounding box
    :param box_thickness: Line width of the bounding box
    :param outline_color: Colour of the contrast line around boxes and labels
    :param outline_thickness: Width of that line on each side; ``0`` disables it
    :param font_size: Label text size in pixels
    :param font_path: TrueType font for labels; ``None`` uses the bundled Geist Mono
    :param reference_height: Frame height the sizes above are defined for
    :param show_confidence: Draw the detection label and confidence
    :param show_manufacturer: Draw the top match in ``detailed`` style
    :param style: ``minimal`` (detection label only) or ``detailed``
    :param label_background: Fill a rectangle behind label text
    :param label_bg_color: Colour of that rectangle
    :param label_text_color: Colour of label text
    """

    box_color: tuple[int, int, int] = (0, 176, 255)  # BGR amber (#FFB000)
    box_thickness: int = 2
    outline_color: tuple[int, int, int] = (17, 17, 17)  # BGR near-black (#111111)
    outline_thickness: int = 1
    font_size: int = 14
    font_path: Path | None = None
    reference_height: int = 480
    show_confidence: bool = True
    show_manufacturer: bool = True
    style: Literal["minimal", "detailed"] = "detailed"
    label_background: bool = True
    label_bg_color: tuple[int, int, int] = (0, 176, 255)  # BGR amber (#FFB000)
    label_text_color: tuple[int, int, int] = (17, 17, 17)  # BGR near-black (#111111)


class FrameRenderer:
    r"""Renders detection annotations on video frames.

    Draws bounding boxes, confidence scores, and manufacturer labels on frames.
    Supports configurable styles and encoding back to JPEG.
    """

    def __init__(self, config: RenderConfig | None = None):
        r"""Initialize frame renderer with configuration.

        :param config: Optional render configuration (uses defaults if None)
        """
        self.config = config or RenderConfig()
        self._fonts: dict[int, ImageFont.FreeTypeFont] = {}
        self._glyphs: dict[tuple[int, str], np.ndarray] = {}
        self._font_warned = False

    def _scale_factor(self, frame: np.ndarray) -> float:
        r"""Compute the size multiplier for a frame.

        :param frame: Frame whose height determines the factor
        :return: ``frame_height / reference_height``, never below 1.0
        """
        return max(1.0, frame.shape[0] / self.config.reference_height)

    def _get_font(self, size: int) -> ImageFont.FreeTypeFont:
        r"""Load the label font at a pixel size, once per size.

        Falls back to Pillow's built-in font, with a single warning, if the
        configured font file cannot be loaded.

        :param size: Font size in pixels
        :return: Font object ready for measuring and drawing
        """
        font = self._fonts.get(size)
        if font is None:
            path = self.config.font_path or DEFAULT_FONT_PATH
            try:
                font = ImageFont.truetype(str(path), size)
            except OSError as e:
                if not self._font_warned:
                    logger.warning(
                        f"Label font {path} unavailable ({e}); "
                        "falling back to Pillow's default font"
                    )
                    self._font_warned = True
                font = ImageFont.load_default(size=size)
            self._fonts[size] = font
        return font

    def _glyph(self, size: int, char: str) -> np.ndarray:
        r"""Rasterise one character, once per size.

        Rasterising with FreeType costs far more than drawing a box, and label
        text changes every frame while its characters do not, so the coverage
        mask of each character is cached and reused.

        :param size: Font size in pixels
        :param char: Single character to rasterise
        :return: ``uint8`` coverage mask, one line high and one advance wide
        """
        key = (size, char)
        mask = self._glyphs.get(key)
        if mask is None:
            font = self._get_font(size)
            ascent, descent = font.getmetrics()
            advance = max(1, round(font.getlength(char)))
            cell = Image.new("L", (advance, ascent + descent), 0)
            ImageDraw.Draw(cell).text((0, 0), char, font=font, fill=255)
            mask = np.asarray(cell)
            self._glyphs[key] = mask
        return mask

    def _text_mask(self, size: int, text: str) -> np.ndarray:
        r"""Build the coverage mask for a line of text from cached characters.

        :param size: Font size in pixels
        :param text: Text to lay out (must not be empty)
        :return: ``uint8`` coverage mask of shape ``(line_height, text_width)``
        """
        return np.concatenate([self._glyph(size, char) for char in text], axis=1)

    def annotate_frame(
        self,
        frame: np.ndarray,
        detections: list[CameraDetection],
        matches: list[list[CameraMatch]] | None = None,
    ) -> np.ndarray:
        r"""Draw annotations on frame.

        Draws bounding boxes and labels for all detections. In detailed mode,
        also shows manufacturer information from matches (if provided).

        :param frame: Input frame as numpy array (H, W, C) in RGB or BGR format
        :param detections: List of camera detections to annotate
        :param matches: Optional list of matches per detection (for full mode)
        :return: Annotated frame as numpy array
        """
        # Make a copy to avoid modifying the original
        annotated = frame.copy()

        # Convert RGB to BGR if needed (OpenCV uses BGR)
        # We'll assume input is RGB and convert
        if len(annotated.shape) == 3 and annotated.shape[2] == 3:
            # Check if it looks like RGB (common case for PIL/numpy)
            # We'll work in BGR for OpenCV
            annotated = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)

        scale = self._scale_factor(annotated)
        box_thickness = max(1, round(self.config.box_thickness * scale))
        outline = 0
        if self.config.outline_thickness > 0:
            outline = max(1, round(self.config.outline_thickness * scale))

        for idx, detection in enumerate(detections):
            # Get bounding box coordinates
            x1, y1 = detection.bbox.x_min, detection.bbox.y_min
            x2, y2 = detection.bbox.x_max, detection.bbox.y_max

            # Box line straddles the bbox edge. The contrast line goes first,
            # so the box drawn on top keeps a dark edge on both sides.
            near = box_thickness // 2
            far = box_thickness - near
            if outline:
                self._draw_ring(
                    annotated,
                    (x1 - near - outline, y1 - near - outline),
                    (x2 + far + outline, y2 + far + outline),
                    box_thickness + 2 * outline,
                    self.config.outline_color,
                )
            self._draw_ring(
                annotated,
                (x1 - near, y1 - near),
                (x2 + far, y2 + far),
                box_thickness,
                self.config.box_color,
            )

            # Prepare labels
            labels = []

            if self.config.show_confidence:
                confidence_pct = detection.confidence * 100
                labels.append(f"{detection.label} {confidence_pct:.1f}%")

            # Add manufacturer info in detailed mode (if matches available)
            if (
                self.config.style == "detailed"
                and self.config.show_manufacturer
                and matches is not None
                and idx < len(matches)
                and matches[idx]
            ):
                # Get top match
                top_match = matches[idx][0]
                manufacturer = getattr(top_match, "source", "Unknown")
                similarity_pct = top_match.score * 100
                labels.append(f"{manufacturer} ({similarity_pct:.1f}%)")

            # Draw labels
            self._draw_labels(annotated, labels, x1, y1, x2, y2, scale)

        # Convert back to RGB for consistency
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        return annotated

    @staticmethod
    def _draw_ring(
        frame: np.ndarray,
        top_left: tuple[int, int],
        bottom_right: tuple[int, int],
        thickness: int,
        color: tuple[int, int, int],
    ) -> None:
        r"""Draw a square-cornered rectangular border.

        ``cv2.rectangle`` rounds the outer corners of thick lines, so the
        border is drawn as four filled bars instead.

        :param frame: Frame to draw on (modified in place)
        :param top_left: Outer top-left corner ``(x, y)``, inclusive
        :param bottom_right: Outer bottom-right corner ``(x, y)``, exclusive
        :param thickness: Border width, measured inwards from the outer edge
        :param color: Border colour
        """
        left, top = top_left
        right, bottom = bottom_right[0] - 1, bottom_right[1] - 1
        inset = thickness - 1
        for start, stop in (
            ((left, top), (right, top + inset)),
            ((left, bottom - inset), (right, bottom)),
            ((left, top), (left + inset, bottom)),
            ((right - inset, top), (right, bottom)),
        ):
            cv2.rectangle(frame, start, stop, color, -1)

    def _draw_labels(
        self,
        frame: np.ndarray,
        labels: list[str],
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        scale: float = 1.0,
    ) -> None:
        r"""Draw text labels above and below bounding box.

        The first label sits flush on the top edge of the box, further labels
        stack below the bottom edge. Each label (background and text together)
        is kept inside the frame, so a box touching the top or bottom edge gets
        its label drawn inside the box instead.

        :param frame: Frame to draw on (modified in place)
        :param labels: List of label strings to draw
        :param x1: Left coordinate of bounding box
        :param y1: Top coordinate of bounding box
        :param x2: Right coordinate of bounding box
        :param y2: Bottom coordinate of bounding box
        :param scale: Size multiplier from :meth:`_scale_factor`
        """
        frame_h, frame_w = frame.shape[:2]
        size = max(1, round(self.config.font_size * scale))
        pad_x = round(6 * scale)
        pad_y = round(2 * scale)
        gap = round(2 * scale)
        box_thickness = max(1, round(self.config.box_thickness * scale))
        near = box_thickness // 2
        far = box_thickness - near
        outline = 0
        if self.config.label_background and self.config.outline_thickness > 0:
            outline = max(1, round(self.config.outline_thickness * scale))
        text_color = np.array(self.config.label_text_color, dtype=np.uint16)

        below_top = y2 + far

        for i, label in enumerate(labels):
            if not label:
                continue
            mask = self._text_mask(size, label)
            width = mask.shape[1] + 2 * pad_x
            height = mask.shape[0] + 2 * pad_y

            # First label on top of the box, the rest stacked below it
            if i == 0:
                top = y1 - near - height
            else:
                top = below_top
                below_top += height + gap + 2 * outline
            left = x1 - near

            # Keep the whole label inside the frame
            left = max(0, min(left, frame_w - width))
            top = max(0, min(top, frame_h - height))

            if self.config.label_background:
                if outline:
                    cv2.rectangle(
                        frame,
                        (left - outline, top - outline),
                        (left + width - 1 + outline, top + height - 1 + outline),
                        self.config.outline_color,
                        -1,
                    )
                cv2.rectangle(
                    frame,
                    (left, top),
                    (left + width - 1, top + height - 1),
                    self.config.label_bg_color,
                    -1,  # Filled rectangle
                )

            # Blend the text over the label's pixels, clipped to the frame
            # (only relevant for a label wider or taller than the frame).
            text_x, text_y = left + pad_x, top + pad_y
            mask = mask[: frame_h - text_y, : frame_w - text_x]
            if mask.size == 0:
                continue
            region = frame[
                text_y : text_y + mask.shape[0], text_x : text_x + mask.shape[1]
            ]
            alpha = mask[:, :, np.newaxis].astype(np.uint16)
            region[:] = (region * (255 - alpha) + text_color * alpha + 127) // 255

    @staticmethod
    def encode_jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
        r"""Encode numpy array frame to JPEG bytes.

        :param frame: Frame as numpy array (H, W, C) in RGB format
        :param quality: JPEG quality (1-100, default 85)
        :return: JPEG-encoded frame as bytes
        :raises ValueError: If encoding fails
        """
        # Ensure quality is in valid range
        quality = max(1, min(100, quality))

        # Convert RGB to BGR for OpenCV encoding
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        else:
            frame_bgr = frame

        # Encode to JPEG
        success, encoded = cv2.imencode(
            ".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality]
        )

        if not success:
            raise ValueError("Failed to encode frame as JPEG")

        return encoded.tobytes()

    def annotate_and_encode(
        self,
        frame: np.ndarray,
        detections: list[CameraDetection],
        matches: list[list[CameraMatch]] | None = None,
        quality: int = 85,
    ) -> bytes:
        r"""Convenience method to annotate and encode in one call.

        :param frame: Input frame as numpy array
        :param detections: List of camera detections to annotate
        :param matches: Optional list of matches per detection
        :param quality: JPEG quality (1-100)
        :return: JPEG-encoded annotated frame
        """
        annotated = self.annotate_frame(frame, detections, matches)
        return self.encode_jpeg(annotated, quality)
