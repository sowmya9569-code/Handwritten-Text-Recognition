"""OpenCV-based line segmentation for multi-line handwritten text images."""

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from src.config import LineSegmentationConfig
from src.preprocessing import cv2_to_pil, deskew_array, is_blank_image, pil_to_cv2


@dataclass(frozen=True)
class LineBoundingBox:
    """Pixel coordinates (x, y, width, height) of a detected text line."""

    x: int
    y: int
    width: int
    height: int


@dataclass
class SegmentedLine:
    """A single cropped handwritten text line ordered from top to bottom."""

    index: int
    bbox: LineBoundingBox
    crop_image: Image.Image


@dataclass
class LineSegmentationResult:
    """Output of line segmentation including crops, overlay preview, and uncertainty info."""

    lines: list[SegmentedLine]
    annotated_image: Image.Image
    is_blank: bool
    message: str
    is_uncertain: bool = False
    warnings: list[str] = field(default_factory=list)


def _extract_foreground_mask(gray: np.ndarray) -> np.ndarray:
    """Build a clean binary ink mask (text = 255, background = 0) under uneven lighting."""
    img_h, img_w = gray.shape
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # Normalize illumination using a smooth background estimate so shadows do not create false ink.
    bg_kernel = max(31, min(101, (min(img_h, img_w) // 8) | 1))
    background = cv2.GaussianBlur(blurred, (bg_kernel, bg_kernel), 0)
    normalized = cv2.divide(blurred, np.maximum(background, 1), scale=255)

    # Guard against blank/low-contrast textured paper without real dark ink.
    if float(np.percentile(normalized, 1)) > 218.0 and float(np.std(normalized)) < 10.0:
        return np.zeros_like(gray, dtype=np.uint8)

    # Combine adaptive local thresholding with Otsu on illumination-normalized image.
    block_size = max(21, min(55, (min(img_h, img_w) // 16) | 1))
    adaptive = cv2.adaptiveThreshold(
        normalized,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        14,
    )
    _, otsu = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    combined = cv2.bitwise_and(adaptive, otsu)

    # Remove tiny isolated specks (area < 4 px) without connecting adjacent lines vertically.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
    cleaned = np.zeros_like(combined)
    for label_id in range(1, num_labels):
        if int(stats[label_id, cv2.CC_STAT_AREA]) >= 4:
            cleaned[labels == label_id] = 255

    return cleaned


def _estimate_char_height(mask: np.ndarray, default_height: int) -> float:
    """Estimate typical stroke/character component height from connected components."""
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    heights: list[int] = []
    img_h = mask.shape[0]
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        comp_h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        if area >= 10 and 4 <= comp_h <= max(12, int(img_h * 0.45)):
            heights.append(comp_h)

    if not heights:
        return float(max(default_height, 16))
    return float(np.percentile(heights, 65))


def _find_active_row_bands(
    row_projection: np.ndarray,
    min_row_pixels: float,
    merge_gap: int,
) -> list[tuple[int, int]]:
    """Group contiguous active rows into (y_start, y_end) line bands."""
    active = row_projection >= min_row_pixels
    raw_bands: list[tuple[int, int]] = []
    in_band = False
    start_y = 0

    for y, is_active in enumerate(active):
        if is_active and not in_band:
            start_y = y
            in_band = True
        elif not is_active and in_band:
            raw_bands.append((start_y, y))
            in_band = False

    if in_band:
        raw_bands.append((start_y, len(active)))

    if not raw_bands:
        return []

    merged: list[tuple[int, int]] = [raw_bands[0]]
    for y_start, y_end in raw_bands[1:]:
        prev_start, prev_end = merged[-1]
        if y_start - prev_end <= merge_gap:
            merged[-1] = (prev_start, y_end)
        else:
            merged.append((y_start, y_end))

    return merged


def _find_local_peaks(values: np.ndarray, min_distance: int, min_height: float) -> list[int]:
    """Find separated local maxima indices in a 1D projection array."""
    candidates: list[int] = []
    n = len(values)
    for i in range(1, n - 1):
        if values[i] >= min_height and values[i] >= values[i - 1] and values[i] >= values[i + 1]:
            candidates.append(i)

    # Sort strongest peaks first and greedily enforce minimum vertical spacing.
    candidates.sort(key=lambda idx: float(values[idx]), reverse=True)
    selected: list[int] = []
    for idx in candidates:
        if all(abs(idx - kept) >= min_distance for kept in selected):
            selected.append(idx)

    selected.sort()
    return selected


def _split_merged_band_via_valleys(
    band: tuple[int, int],
    row_projection: np.ndarray,
    char_height: float,
    min_line_height: int,
    valley_split_ratio: float,
) -> tuple[list[tuple[int, int]], bool]:
    """Split a merged multi-line band at deep horizontal-projection valleys.

    Returns (resulting_bands, split_through_nonzero_valley).
    """
    y_start, y_end = band
    band_height = y_end - y_start
    min_peak_sep = max(min_line_height, int(round(char_height * 0.85)))

    if band_height < min_peak_sep * 2:
        return [band], False

    sub_proj = row_projection[y_start:y_end].astype(np.float32)
    smooth_win = max(3, min(9, int(round(char_height * 0.2)) | 1))
    smoothed = np.convolve(
        sub_proj,
        np.ones(smooth_win, dtype=np.float32) / smooth_win,
        mode="same",
    )

    band_max = float(np.max(smoothed))
    if band_max <= 0:
        return [band], False

    peaks = _find_local_peaks(
        values=smoothed,
        min_distance=min_peak_sep,
        min_height=max(4.0, band_max * 0.22),
    )
    if len(peaks) < 2:
        return [band], False

    # Look for the deepest valley between adjacent peaks to decide whether to split.
    best_split: tuple[int, float] | None = None
    best_score = float("inf")
    for p_left, p_right in zip(peaks[:-1], peaks[1:]):
        if p_right - p_left < min_peak_sep:
            continue
        valley_segment = smoothed[p_left : p_right + 1]
        local_rel = int(np.argmin(valley_segment))
        valley_idx = p_left + local_rel
        valley_val = float(sub_proj[valley_idx])
        ref_min_peak = min(float(smoothed[p_left]), float(smoothed[p_right]))
        ratio = valley_val / max(ref_min_peak, 1e-5)

        if ratio <= valley_split_ratio and ratio < best_score:
            best_score = ratio
            best_split = (valley_idx, valley_val)

    if best_split is None:
        return [band], False

    valley_offset, valley_val = best_split
    split_y = y_start + valley_offset
    upper = (y_start, split_y)
    lower = (split_y + 1, y_end)

    if upper[1] - upper[0] < min_line_height or lower[1] - lower[0] < min_line_height:
        return [band], False

    upper_bands, upper_nonzero = _split_merged_band_via_valleys(
        upper, row_projection, char_height, min_line_height, valley_split_ratio
    )
    lower_bands, lower_nonzero = _split_merged_band_via_valleys(
        lower, row_projection, char_height, min_line_height, valley_split_ratio
    )
    had_touching_split = (valley_val > 0.0) or upper_nonzero or lower_nonzero
    return upper_bands + lower_bands, had_touching_split


def _merge_tiny_fragments(
    bands: list[tuple[int, int]],
    mask: np.ndarray,
    min_line_height: int,
    adaptive_dot_gap: int,
) -> list[tuple[int, int]]:
    """Re-attach tiny vertical fragments (e.g., detached i/j dots) to neighboring lines."""
    if len(bands) <= 1:
        return bands

    heights = [y2 - y1 for y1, y2 in bands]
    substantial = [h for h in heights if h >= min_line_height]
    median_h = float(np.median(substantial)) if substantial else float(np.median(heights))

    ink_totals = [int(np.count_nonzero(mask[y1:y2, :])) for y1, y2 in bands]
    median_ink = float(np.median(ink_totals)) if ink_totals else 0.0

    # Identify fragments that are clearly too short and faint to be an independent text line.
    is_fragment: list[bool] = []
    for (y1, y2), ink in zip(bands, ink_totals):
        h = y2 - y1
        short_sliver = h < max(min_line_height, int(round(median_h * 0.42)))
        low_ink = median_ink > 0 and ink < median_ink * 0.18
        is_fragment.append(short_sliver and low_ink)

    merged: list[tuple[int, int]] = []
    skip_next = False
    for i, band in enumerate(bands):
        if skip_next:
            skip_next = False
            continue

        if not is_fragment[i]:
            merged.append(band)
            continue

        dist_prev = band[0] - merged[-1][1] if merged else float("inf")
        dist_next = bands[i + 1][0] - band[1] if i + 1 < len(bands) else float("inf")

        if dist_prev <= adaptive_dot_gap and dist_prev <= dist_next and merged:
            merged[-1] = (merged[-1][0], band[1])
        elif dist_next <= adaptive_dot_gap and i + 1 < len(bands):
            merged.append((band[0], bands[i + 1][1]))
            skip_next = True
        elif (band[1] - band[0]) >= min_line_height:
            merged.append(band)

    return merged


def _draw_line_annotations(
    bgr_image: np.ndarray,
    lines: list[SegmentedLine],
) -> Image.Image:
    """Draw numbered bounding boxes for each detected line on a copy of the image."""
    annotated = bgr_image.copy()
    for line in lines:
        b = line.bbox
        cv2.rectangle(
            annotated,
            (b.x, b.y),
            (b.x + b.width, b.y + b.height),
            color=(22, 119, 255),
            thickness=2,
        )
        label = f"Line {line.index}"
        text_y = max(18, b.y - 6)
        cv2.putText(
            annotated,
            label,
            (b.x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (22, 119, 255),
            2,
            cv2.LINE_AA,
        )
    return cv2_to_pil(annotated)


def segment_text_lines(
    image: Image.Image,
    config: LineSegmentationConfig | None = None,
) -> LineSegmentationResult:
    """Detect, crop, and top-to-bottom sort handwritten text lines from an image."""
    cfg = config or LineSegmentationConfig()
    bgr = pil_to_cv2(image)

    if is_blank_image(bgr):
        return LineSegmentationResult(
            lines=[],
            annotated_image=cv2_to_pil(bgr),
            is_blank=True,
            message="The uploaded image appears blank or uniform with no detectable text.",
            is_uncertain=False,
        )

    if cfg.deskew_before_segmentation:
        bgr, _ = deskew_array(bgr)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = _extract_foreground_mask(gray)

    total_fg_pixels = int(np.count_nonzero(mask))
    if total_fg_pixels < cfg.min_foreground_pixels:
        return LineSegmentationResult(
            lines=[],
            annotated_image=cv2_to_pil(bgr),
            is_blank=True,
            message="No handwriting strokes were detected in the image.",
            is_uncertain=False,
        )

    img_height, img_width = gray.shape
    char_height = _estimate_char_height(mask, cfg.min_line_height)

    # Compute lightly smoothed horizontal projection profile.
    raw_proj = np.count_nonzero(mask, axis=1).astype(np.float32)
    row_projection = np.convolve(
        raw_proj,
        np.array([0.25, 0.5, 0.25], dtype=np.float32),
        mode="same",
    )

    nz_proj = row_projection[row_projection > 0]
    ref_peak = float(np.percentile(nz_proj, 90)) if len(nz_proj) > 0 else 0.0
    min_row_pixels = max(2.0, min(6.0, ref_peak * 0.02))

    # Adaptive line-gap: allow user config while keeping gap small enough not to bridge lines.
    adaptive_dot_gap = max(cfg.min_line_gap, min(12, int(round(char_height * 0.18))))
    initial_bands = _find_active_row_bands(
        row_projection=row_projection,
        min_row_pixels=min_row_pixels,
        merge_gap=cfg.min_line_gap,
    )

    # Split any merged adjacent lines using horizontal-projection peak & valley analysis.
    split_bands: list[tuple[int, int]] = []
    had_touching_split = False
    for band in initial_bands:
        if band[1] - band[0] >= max(4, cfg.min_line_height // 2):
            sub_bands, touched = _split_merged_band_via_valleys(
                band=band,
                row_projection=raw_proj,
                char_height=char_height,
                min_line_height=cfg.min_line_height,
                valley_split_ratio=cfg.valley_split_ratio,
            )
            split_bands.extend(sub_bands)
            had_touching_split = had_touching_split or touched

    # Re-merge tiny isolated fragments (like detached dots over 'i'/'j') to avoid splitting one line.
    final_bands = _merge_tiny_fragments(
        bands=split_bands,
        mask=mask,
        min_line_height=cfg.min_line_height,
        adaptive_dot_gap=adaptive_dot_gap,
    )

    # Filter out bands with insufficient ink or height and sort top-to-bottom.
    valid_bands: list[tuple[int, int, int, int]] = []
    for y1, y2 in final_bands:
        if y2 - y1 < cfg.min_line_height:
            continue
        band_mask = mask[y1:y2, :]
        if int(np.count_nonzero(band_mask)) < cfg.min_foreground_pixels:
            continue
        col_indices = np.where(np.any(band_mask > 0, axis=0))[0]
        if len(col_indices) == 0:
            continue
        x1 = int(col_indices[0])
        x2 = int(col_indices[-1]) + 1
        if x2 - x1 < 8:
            continue
        valid_bands.append((x1, y1, x2, y2))

    valid_bands.sort(key=lambda b: (b[1], b[0]))

    if not valid_bands:
        return LineSegmentationResult(
            lines=[],
            annotated_image=cv2_to_pil(bgr),
            is_blank=False,
            message=(
                "Could not segment distinct text lines from this image. "
                "Try improving contrast, cropping closer to the paragraph, or switching to Single-Line mode."
            ),
            is_uncertain=True,
            warnings=["No valid horizontal text bands met the line height and ink thresholds."],
        )

    # Apply configurable vertical/horizontal padding while clamping vertical expansion at
    # neighboring line midpoints so adjacent lines never bleed into one another's crop.
    v_pad = max(0, cfg.vertical_padding)
    h_pad = max(0, cfg.horizontal_padding)
    raw_boxes: list[LineBoundingBox] = []

    for i, (x1, y1, x2, y2) in enumerate(valid_bands):
        prev_y2 = valid_bands[i - 1][3] if i > 0 else 0
        next_y1 = valid_bands[i + 1][1] if i + 1 < len(valid_bands) else img_height

        max_top_pad = (y1 - prev_y2) // 2 if i > 0 else y1
        max_bottom_pad = (next_y1 - y2) // 2 if i + 1 < len(valid_bands) else (img_height - y2)

        py1 = max(0, y1 - min(v_pad, max_top_pad))
        py2 = min(img_height, y2 + min(v_pad, max_bottom_pad))
        px1 = max(0, x1 - h_pad)
        px2 = min(img_width, x2 + h_pad)

        raw_boxes.append(
            LineBoundingBox(
                x=px1,
                y=py1,
                width=px2 - px1,
                height=py2 - py1,
            )
        )

    segmented_lines: list[SegmentedLine] = []
    for idx, box in enumerate(raw_boxes, start=1):
        crop_bgr = bgr[box.y : box.y + box.height, box.x : box.x + box.width]
        segmented_lines.append(
            SegmentedLine(
                index=idx,
                bbox=box,
                crop_image=cv2_to_pil(crop_bgr),
            )
        )

    # Uncertainty checks to alert the user when line boundaries may be ambiguous.
    warnings: list[str] = []
    line_heights = [b.height for b in raw_boxes]
    median_line_h = float(np.median(line_heights))

    if had_touching_split:
        warnings.append(
            "Some adjacent lines had overlapping ascenders/descenders and were split at a weak projection valley."
        )
    if len(raw_boxes) > 1 and any(h > median_line_h * 1.85 for h in line_heights):
        warnings.append(
            "At least one detected crop is significantly taller than the others and may still contain merged lines. "
            "Try increasing Split Sensitivity or enabling Auto-Deskew in the sidebar."
        )
    elif len(raw_boxes) == 1 and raw_boxes[0].height > max(char_height * 3.0, 120):
        warnings.append(
            "Only one tall text region was detected. If your image has multiple tightly spaced lines, "
            "try increasing Split Sensitivity or adjusting Min Line Height."
        )

    annotated_pil = _draw_line_annotations(bgr, segmented_lines)
    return LineSegmentationResult(
        lines=segmented_lines,
        annotated_image=annotated_pil,
        is_blank=False,
        message=f"Detected {len(segmented_lines)} text line(s).",
        is_uncertain=bool(warnings),
        warnings=warnings,
    )
