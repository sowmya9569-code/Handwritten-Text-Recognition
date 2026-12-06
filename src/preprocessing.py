"""OpenCV-based image preprocessing pipeline for handwritten text images."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from src.config import PreprocessingConfig


@dataclass
class PreprocessingResult:
    """Holds the preprocessed PIL image and a summary of steps applied."""

    processed_image: Image.Image
    steps_applied: list[str]


def pil_to_cv2(image: Image.Image) -> np.ndarray:
    """Convert a PIL Image to an OpenCV BGR numpy array.

    Transparent regions (alpha channel) are composited onto a white background
    so dark transparent pixels do not obscure handwritten strokes.
    """
    if not isinstance(image, Image.Image):
        raise ValueError("Expected a PIL.Image.Image instance.")

    if image.width <= 0 or image.height <= 0:
        raise ValueError("Input image has invalid zero dimensions.")

    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        composited = image.convert("RGB")

    rgb_array = np.array(composited, dtype=np.uint8)
    return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)


def cv2_to_pil(image_array: np.ndarray) -> Image.Image:
    """Convert an OpenCV grayscale or BGR numpy array to an RGB PIL Image."""
    if image_array is None or image_array.size == 0:
        raise ValueError("Cannot convert an empty image array.")

    if image_array.ndim == 2:
        rgb_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
    elif image_array.ndim == 3 and image_array.shape[2] == 3:
        rgb_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"Unsupported image array shape: {image_array.shape}")

    return Image.fromarray(rgb_array)


def is_blank_image(image_array: np.ndarray, std_threshold: float = 2.0) -> bool:
    """Return True if an image array is visually uniform/empty."""
    if image_array is None or image_array.size == 0:
        return True
    gray = image_array if image_array.ndim == 2 else cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
    return float(np.std(gray)) < std_threshold


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate small skew angle (in degrees) of dark text on light background."""
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 20:
        return 0.0

    rect = cv2.minAreaRect(coords)
    angle = rect[-1]

    # Normalize OpenCV minAreaRect angle to [-45, 45] range.
    if angle < -45.0:
        angle = -(90.0 + angle)
    elif angle > 45.0:
        angle = 90.0 - angle
    else:
        angle = -angle

    # Guard against large erroneous rotations on short words or square boxes.
    if abs(angle) < 0.5 or abs(angle) > 15.0:
        return 0.0
    return float(angle)


def rotate_with_white_border(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate an image by `angle` degrees around its center with white padding."""
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    border_val = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def deskew_array(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Estimate and correct small skew on a grayscale or BGR image array."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    angle = estimate_skew_angle(gray)
    if angle == 0.0:
        return image, 0.0
    return rotate_with_white_border(image, angle), angle


def _enhance_contrast_preserving_bg(image: np.ndarray) -> np.ndarray:
    """Normalize uneven illumination and stretch contrast without blotchy paper artifacts."""
    if image.ndim == 2:
        img_h, img_w = image.shape
        bg_kernel = max(31, min(101, (min(img_h, img_w) // 4) | 1))
        background = cv2.GaussianBlur(image, (bg_kernel, bg_kernel), 0)
        normalized = cv2.divide(image, np.maximum(background, 1), scale=255)

        lo, hi = np.percentile(normalized, (2, 98))
        if hi - lo > 25:
            stretched = np.clip((normalized.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255)
            return stretched.astype(np.uint8)
        return normalized

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    enhanced_l = _enhance_contrast_preserving_bg(l_channel)
    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _apply_unsharp_mask(image: np.ndarray) -> np.ndarray:
    """Gently sharpen ink strokes so thin characters stay clear after ViT resizing."""
    blurred = cv2.GaussianBlur(image, (0, 0), 1.0)
    return cv2.addWeighted(image, 1.25, blurred, -0.25, 0)


def _upscale_if_too_short(image: np.ndarray, min_height: int) -> tuple[np.ndarray, bool]:
    """Proportionally upscale small crops so thin vertical strokes are preserved."""
    if min_height <= 0:
        return image, False
    height, width = image.shape[:2]
    if height >= min_height:
        return image, False
    scale = min_height / float(height)
    new_width = max(1, int(round(width * scale)))
    resized = cv2.resize(image, (new_width, min_height), interpolation=cv2.INTER_CUBIC)
    return resized, True


def preprocess_image(
    image: Image.Image,
    config: PreprocessingConfig | None = None,
) -> PreprocessingResult:
    """Apply configurable OpenCV preprocessing and return an RGB PIL Image.

    TrOCR expects a 3-channel RGB image. Even when grayscale or thresholding is
    applied, the final output is converted back to RGB for the TrOCR processor.
    """
    cfg = config or PreprocessingConfig()
    steps_applied: list[str] = []

    current = pil_to_cv2(image)

    if cfg.to_grayscale or cfg.binarize or cfg.deskew:
        current = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        steps_applied.append("Grayscale conversion")

    current, was_upscaled = _upscale_if_too_short(current, cfg.min_height)
    if was_upscaled:
        steps_applied.append(f"Minimum-height upscale ({cfg.min_height}px)")

    if cfg.denoise:
        # Bilateral filtering reduces background noise while keeping pen edges crisp.
        current = cv2.bilateralFilter(current, d=5, sigmaColor=25, sigmaSpace=25)
        steps_applied.append("Edge-preserving bilateral denoise")

    if cfg.enhance_contrast:
        current = _enhance_contrast_preserving_bg(current)
        steps_applied.append("Illumination-normalized contrast stretch")

    if cfg.sharpen:
        current = _apply_unsharp_mask(current)
        steps_applied.append("Unsharp stroke sharpening")

    if cfg.deskew:
        current, angle = deskew_array(current)
        if angle != 0.0:
            steps_applied.append(f"Deskew rotation ({angle:.1f}°)")
        else:
            steps_applied.append("Deskew check (no significant skew)")

    if cfg.binarize:
        if current.ndim != 2:
            current = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        current = cv2.adaptiveThreshold(
            current,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            21,
            10,
        )
        steps_applied.append("Adaptive Gaussian thresholding")

    if cfg.pad_margin > 0:
        border_val = 255 if current.ndim == 2 else (255, 255, 255)
        current = cv2.copyMakeBorder(
            current,
            cfg.pad_margin,
            cfg.pad_margin,
            cfg.pad_margin,
            cfg.pad_margin,
            borderType=cv2.BORDER_CONSTANT,
            value=border_val,
        )
        steps_applied.append(f"White border padding ({cfg.pad_margin}px)")

    if not steps_applied:
        steps_applied.append("No preprocessing filters enabled (original RGB)")

    processed_pil = cv2_to_pil(current)
    return PreprocessingResult(processed_image=processed_pil, steps_applied=steps_applied)
