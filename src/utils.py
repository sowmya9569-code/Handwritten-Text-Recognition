"""Utility functions for loading and validating image inputs and sample files."""

from pathlib import Path
from typing import BinaryIO

from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import (
    SAMPLE_GALLERY_METADATA,
    SAMPLE_IMAGES_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
    SampleMetadata,
)


def validate_and_load_image(source: str | Path | BinaryIO) -> Image.Image:
    """Safely open an image from a path or file-like object with EXIF orientation fix."""
    try:
        if hasattr(source, "seek"):
            source.seek(0)
        with Image.open(source) as img:
            img.load()
            transposed = ImageOps.exif_transpose(img)
            return transposed.copy()
    except (FileNotFoundError, UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Could not open image file. Ensure it is a valid image ({exc}).") from exc


def list_sample_images(sample_dir: Path = SAMPLE_IMAGES_DIR) -> list[Path]:
    """Return sorted paths to supported image files in `sample_dir`."""
    if not sample_dir.exists() or not sample_dir.is_dir():
        return []

    allowed = {f".{ext.lower()}" for ext in SUPPORTED_IMAGE_EXTENSIONS}
    return sorted(
        path
        for path in sample_dir.iterdir()
        if path.is_file() and path.suffix.lower() in allowed
    )


def get_sample_gallery_entries(
    sample_dir: Path = SAMPLE_IMAGES_DIR,
) -> list[tuple[Path, SampleMetadata]]:
    """Return existing local sample images paired with clean display metadata."""
    meta_by_name = {item.filename: item for item in SAMPLE_GALLERY_METADATA}
    entries: list[tuple[Path, SampleMetadata]] = []

    for item in SAMPLE_GALLERY_METADATA:
        path = sample_dir / item.filename
        if path.is_file():
            entries.append((path, item))

    # Also include any additional user-added image files in sample_images/.
    for path in list_sample_images(sample_dir):
        if path.name not in meta_by_name:
            entries.append(
                (
                    path,
                    SampleMetadata(
                        filename=path.name,
                        title=path.stem.replace("_", " ").title(),
                        category="Custom Sample",
                        recommended_mode="Multi-Line (Paragraph)",
                        description="Local sample image stored in sample_images/.",
                    ),
                )
            )
    return entries
