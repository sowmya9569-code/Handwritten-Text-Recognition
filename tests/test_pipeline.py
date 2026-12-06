"""Verification unit tests for preprocessing, line segmentation, utilities, and model helpers."""

from pathlib import Path
import sys
import unittest

from PIL import Image, ImageDraw
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SAMPLE_IMAGES_DIR, LineSegmentationConfig, PreprocessingConfig
from src.line_segmentation import segment_text_lines
from src.model import (
    TrOCRModelError,
    configure_cpu_runtime,
    get_device,
    load_trocr_model,
    recognize_multiline_text,
)
from src.preprocessing import cv2_to_pil, pil_to_cv2, preprocess_image
from src.utils import get_sample_gallery_entries, list_sample_images, validate_and_load_image


class _FakeProcessor:
    """Minimal processor stub for offline multi-line combination testing."""

    def __call__(self, images, return_tensors="pt"):
        class _Inputs:
            pixel_values = torch.zeros((1, 3, 16, 16), dtype=torch.float32)

        return _Inputs()

    def batch_decode(self, generated_ids, skip_special_tokens=True):
        idx = int(generated_ids[0][0].item())
        return [f"Line {idx} text"]


class _FakeModel:
    """Minimal model stub returning deterministic token IDs per call."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, pixel_values, max_new_tokens=64, num_beams=1, **kwargs):
        self.calls += 1
        return torch.tensor([[self.calls]])


class TestHandwrittenTextRecognitionPipeline(unittest.TestCase):
    """Offline unit tests for preprocessing, segmentation, and input validation."""

    def test_pil_cv2_roundtrip_rgba(self) -> None:
        rgba = Image.new("RGBA", (120, 40), (255, 255, 255, 0))
        arr = pil_to_cv2(rgba)
        self.assertEqual(arr.shape, (40, 120, 3))
        restored = cv2_to_pil(arr)
        self.assertEqual(restored.mode, "RGB")
        self.assertEqual(restored.size, (120, 40))

    def test_preprocess_image_with_padding_and_binarize(self) -> None:
        img = Image.new("RGB", (200, 80), color=(245, 245, 245))
        cfg = PreprocessingConfig(
            to_grayscale=True,
            denoise=True,
            enhance_contrast=True,
            sharpen=True,
            binarize=True,
            deskew=True,
            min_height=64,
            pad_margin=10,
        )
        result = preprocess_image(img, cfg)
        self.assertEqual(result.processed_image.mode, "RGB")
        self.assertEqual(result.processed_image.size, (220, 100))
        self.assertGreaterEqual(len(result.steps_applied), 5)

    def test_preprocess_upscales_short_crop(self) -> None:
        img = Image.new("RGB", (120, 32), color=(250, 250, 250))
        cfg = PreprocessingConfig(min_height=64, pad_margin=0)
        result = preprocess_image(img, cfg)
        self.assertEqual(result.processed_image.size, (240, 64))

    def test_configure_cpu_runtime_returns_positive_threads(self) -> None:
        threads = configure_cpu_runtime()
        self.assertGreaterEqual(threads, 1)

    def test_validate_and_load_invalid_image_raises(self) -> None:
        with self.assertRaises(ValueError):
            validate_and_load_image(PROJECT_ROOT / "nonexistent_file.png")

    def test_load_trocr_model_empty_id_raises(self) -> None:
        with self.assertRaises(TrOCRModelError):
            load_trocr_model("")

    def test_get_device_returns_valid_torch_device(self) -> None:
        device = get_device()
        self.assertIn(device.type, ("cpu", "cuda"))

    def test_sample_images_discovered(self) -> None:
        samples = list_sample_images()
        self.assertGreaterEqual(len(samples), 9)
        self.assertTrue(all(p.exists() for p in samples))

    def test_sample_gallery_entries_metadata_and_files(self) -> None:
        entries = get_sample_gallery_entries()
        self.assertGreaterEqual(len(entries), 9)
        for path, meta in entries:
            self.assertTrue(path.is_file())
            self.assertTrue(bool(meta.title))
            self.assertTrue(bool(meta.category))

    def test_segment_blank_image_handled_gracefully(self) -> None:
        blank = Image.new("RGB", (400, 200), color=(255, 255, 255))
        result = segment_text_lines(blank)
        self.assertTrue(result.is_blank)
        self.assertEqual(result.lines, [])
        self.assertTrue(bool(result.message))

    def test_segment_tiny_specks_returns_empty_lines_without_crash(self) -> None:
        img = Image.new("RGB", (400, 200), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([50, 50, 52, 52], fill=(0, 0, 0))
        result = segment_text_lines(
            img,
            LineSegmentationConfig(min_line_height=15, min_foreground_pixels=40),
        )
        self.assertEqual(result.lines, [])
        self.assertTrue(bool(result.message))

    def test_segment_two_adjacent_lines_with_bridging_descender_splits_cleanly(self) -> None:
        """Two adjacent lines bridged by a thin descender stroke must still yield 2 crops."""
        img = Image.new("RGB", (500, 160), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        # Line 1 core strokes
        draw.rectangle([40, 24, 420, 54], fill=(25, 25, 25))
        # Thin descender connecting line 1 down toward line 2
        draw.rectangle([180, 54, 184, 86], fill=(25, 25, 25))
        # Line 2 core strokes
        draw.rectangle([40, 86, 390, 116], fill=(25, 25, 25))

        result = segment_text_lines(img, LineSegmentationConfig(vertical_padding=4))
        self.assertEqual(len(result.lines), 2)
        self.assertLess(result.lines[0].bbox.y, result.lines[1].bbox.y)
        # Vertical padding must not cause adjacent line boxes to overlap
        line1_bottom = result.lines[0].bbox.y + result.lines[0].bbox.height
        self.assertLessEqual(line1_bottom, result.lines[1].bbox.y + 1)

    def test_segment_single_line_with_dots_does_not_over_split(self) -> None:
        """A single line with detached i/j dots above must stay 1 crop."""
        img = Image.new("RGB", (450, 120), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        # Detached small dots just above the line body
        draw.rectangle([120, 32, 125, 36], fill=(20, 20, 20))
        draw.rectangle([260, 32, 265, 36], fill=(20, 20, 20))
        # Main line body
        draw.rectangle([40, 44, 380, 74], fill=(20, 20, 20))

        result = segment_text_lines(img)
        self.assertEqual(len(result.lines), 1)

    def test_segment_synthetic_three_lines_sorted_top_to_bottom(self) -> None:
        img = Image.new("RGB", (500, 240), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 25, 420, 50], fill=(20, 20, 20))
        draw.rectangle([40, 100, 380, 125], fill=(20, 20, 20))
        draw.rectangle([40, 175, 300, 200], fill=(20, 20, 20))

        result = segment_text_lines(img)
        self.assertFalse(result.is_blank)
        self.assertEqual(len(result.lines), 3)
        y_coords = [line.bbox.y for line in result.lines]
        self.assertEqual(y_coords, sorted(y_coords))
        self.assertEqual([line.index for line in result.lines], [1, 2, 3])

    def test_segment_sample_images_single_two_and_three_lines(self) -> None:
        single_img = validate_and_load_image(SAMPLE_IMAGES_DIR / "sample_hello_world.png")
        self.assertEqual(len(segment_text_lines(single_img).lines), 1)

        two_img = validate_and_load_image(SAMPLE_IMAGES_DIR / "sample_two_lines_tight.png")
        two_res = segment_text_lines(two_img)
        self.assertEqual(len(two_res.lines), 2)
        self.assertLess(two_res.lines[0].bbox.y, two_res.lines[1].bbox.y)

        multi_img = validate_and_load_image(SAMPLE_IMAGES_DIR / "sample_multiline_paragraph.png")
        multi_res = segment_text_lines(multi_img)
        self.assertEqual(len(multi_res.lines), 3)
        self.assertLess(multi_res.lines[0].bbox.y, multi_res.lines[1].bbox.y)
        self.assertLess(multi_res.lines[1].bbox.y, multi_res.lines[2].bbox.y)

    def test_recognize_multiline_text_empty_raises(self) -> None:
        with self.assertRaises(TrOCRModelError):
            recognize_multiline_text(
                line_images=[],
                processor=_FakeProcessor(),  # type: ignore[arg-type]
                model=_FakeModel(),  # type: ignore[arg-type]
                device=torch.device("cpu"),
            )

    def test_recognize_multiline_text_combines_lines_with_newlines(self) -> None:
        crops = [Image.new("RGB", (100, 30), color=(255, 255, 255)) for _ in range(3)]
        progress_updates: list[tuple[int, int]] = []
        result = recognize_multiline_text(
            line_images=crops,
            processor=_FakeProcessor(),  # type: ignore[arg-type]
            model=_FakeModel(),  # type: ignore[arg-type]
            device=torch.device("cpu"),
            progress_callback=lambda done, total: progress_updates.append((done, total)),
        )
        self.assertEqual(len(result.lines), 3)
        self.assertEqual(result.combined_text, "Line 1 text\nLine 2 text\nLine 3 text")
        self.assertEqual(progress_updates, [(1, 3), (2, 3), (3, 3)])


if __name__ == "__main__":
    unittest.main()
