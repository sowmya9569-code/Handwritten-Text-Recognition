"""Central configuration constants for the Handwritten Text Recognition app."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGES_DIR = PROJECT_ROOT / "sample_images"

APP_TITLE = "Handwritten Text Recognition"
APP_FULL_TITLE = "Handwritten Text Recognition Using Deep Learning"
APP_SUBTITLE = (
    "Deep Learning OCR system powered by PyTorch, OpenCV, and Hugging Face TrOCR "
    "for single-line and multi-line handwritten documents."
)

NAV_SECTIONS = (
    "Home",
    "Handwriting Recognition",
    "Sample Gallery",
    "How It Works",
    "About Project",
)

SUPPORTED_IMAGE_EXTENSIONS = ("jpg", "jpeg", "png")
RECOGNITION_MODES = ("Single-Line", "Multi-Line (Paragraph)")

TROCR_MODELS: dict[str, dict[str, str]] = {
    "microsoft/trocr-base-handwritten": {
        "label": "TrOCR Base Handwritten (Recommended)",
        "description": (
            "Higher-accuracy TrOCR-Base checkpoint fine-tuned on IAM handwritten text "
            "(~1.3 GB first-time download)."
        ),
    },
    "microsoft/trocr-small-handwritten": {
        "label": "TrOCR Small Handwritten (Optional Fast CPU)",
        "description": (
            "Lighter TrOCR-Small checkpoint (~240 MB download). Faster on CPU, "
            "with lower consistency on short words or noisy inputs."
        ),
    },
}

DEFAULT_MODEL_ID = "microsoft/trocr-base-handwritten"

CONFIDENCE_MEAN_THRESHOLD = 0.70
CONFIDENCE_MIN_TOKEN_THRESHOLD = 0.20


@dataclass(frozen=True)
class SampleMetadata:
    """Display metadata for a local sample handwriting image (no hardcoded outputs)."""

    filename: str
    title: str
    category: str
    recommended_mode: str
    description: str


SAMPLE_GALLERY_METADATA: tuple[SampleMetadata, ...] = (
    SampleMetadata(
        filename="sample_hello_world.png",
        title="Basic Script Line",
        category="Single-Line Handwriting",
        recommended_mode="Single-Line",
        description="Clean single-line script phrase on off-white paper.",
    ),
    SampleMetadata(
        filename="sample_handwriting_note.png",
        title="Neat Script Phrase",
        category="Neat Handwriting",
        recommended_mode="Single-Line",
        description="Evenly spaced neat handwritten phrase.",
    ),
    SampleMetadata(
        filename="sample_cursive_note.png",
        title="Flowing Cursive Line",
        category="Cursive Handwriting",
        recommended_mode="Single-Line",
        description="Slanted cursive style testing connected letter strokes.",
    ),
    SampleMetadata(
        filename="sample_neat_print.png",
        title="Clean Print Style",
        category="Different Style (Print)",
        recommended_mode="Single-Line",
        description="Block-print handwritten style with clear letter spacing.",
    ),
    SampleMetadata(
        filename="sample_two_lines_tight.png",
        title="Closely Spaced Lines",
        category="Closely Spaced (2-Line)",
        recommended_mode="Multi-Line (Paragraph)",
        description="Tightly stacked two-line sample with subtle lighting gradient.",
    ),
    SampleMetadata(
        filename="sample_casual_two_lines.png",
        title="Casual Ballpoint Note",
        category="Two-Line Handwriting",
        recommended_mode="Multi-Line (Paragraph)",
        description="Two-line casual ballpoint-style handwritten note.",
    ),
    SampleMetadata(
        filename="sample_multiline_paragraph.png",
        title="Three-Line Script Note",
        category="Three-Line Handwriting",
        recommended_mode="Multi-Line (Paragraph)",
        description="Three stacked script lines segmented top-to-bottom.",
    ),
    SampleMetadata(
        filename="sample_bradley_three_lines.png",
        title="Loose Hand Three-Line",
        category="Different Style (3-Line)",
        recommended_mode="Multi-Line (Paragraph)",
        description="Three-line note in an expressive, loose handwritten style.",
    ),
    SampleMetadata(
        filename="sample_paragraph_four_lines.png",
        title="Four-Line Paragraph",
        category="Multi-Line Paragraph",
        recommended_mode="Multi-Line (Paragraph)",
        description="Full four-line paragraph demonstrating multi-line reading order.",
    ),
)


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration options for OpenCV image preprocessing."""

    to_grayscale: bool = True
    denoise: bool = True
    enhance_contrast: bool = True
    sharpen: bool = True
    binarize: bool = False
    deskew: bool = False
    min_height: int = 64
    pad_margin: int = 12


@dataclass(frozen=True)
class LineSegmentationConfig:
    """Configuration options for OpenCV multi-line text segmentation."""

    min_line_height: int = 12
    min_line_gap: int = 4
    vertical_padding: int = 4
    horizontal_padding: int = 8
    valley_split_ratio: float = 0.35
    deskew_before_segmentation: bool = False
    min_foreground_pixels: int = 25


@dataclass(frozen=True)
class GenerationConfig:
    """Text decoding settings for TrOCR model generation."""

    max_new_tokens: int = 48
    num_beams: int = 1
    use_cache: bool = True
