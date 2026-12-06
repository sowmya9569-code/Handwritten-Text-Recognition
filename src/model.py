"""PyTorch and Hugging Face TrOCR model loading and inference helpers."""

from dataclasses import dataclass
import os
import time
from typing import Callable

from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from src.config import (
    CONFIDENCE_MEAN_THRESHOLD,
    CONFIDENCE_MIN_TOKEN_THRESHOLD,
    DEFAULT_MODEL_ID,
    GenerationConfig,
)


class TrOCRModelError(RuntimeError):
    """Raised when loading or running the TrOCR model fails."""


@dataclass(frozen=True)
class RecognitionResult:
    """Structured output returned by single-line TrOCR inference."""

    text: str
    inference_seconds: float
    device: str
    model_id: str
    confidence: float | None = None
    min_token_confidence: float | None = None
    is_low_confidence: bool = False


@dataclass(frozen=True)
class LineRecognitionItem:
    """Recognition output for a single segmented line."""

    line_number: int
    text: str
    inference_seconds: float
    confidence: float | None = None
    min_token_confidence: float | None = None
    is_low_confidence: bool = False


@dataclass(frozen=True)
class MultiLineRecognitionResult:
    """Combined recognition output for multi-line handwritten text."""

    lines: list[LineRecognitionItem]
    combined_text: str
    total_inference_seconds: float
    device: str
    model_id: str


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_cpu_runtime() -> int:
    """Configure PyTorch CPU runtime threads and oneDNN/MKLDNN safely."""
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = True

    logical_cores = os.cpu_count() or 4
    target_threads = max(1, min(logical_cores, torch.get_num_threads() or logical_cores))
    torch.set_num_threads(target_threads)

    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch raises if parallel inter-op work has already begun in this process.
        pass

    return torch.get_num_threads()


def load_trocr_model(
    model_id: str = DEFAULT_MODEL_ID,
) -> tuple[TrOCRProcessor, VisionEncoderDecoderModel, torch.device]:
    """Load a pretrained TrOCR processor and model onto the available device."""
    if not model_id or not model_id.strip():
        raise TrOCRModelError("Model ID must be a non-empty Hugging Face model identifier.")

    device = get_device()
    if device.type == "cpu":
        configure_cpu_runtime()

    try:
        processor = TrOCRProcessor.from_pretrained(model_id)
        model = VisionEncoderDecoderModel.from_pretrained(model_id)
        # Ensure KV-cache is enabled for fast autoregressive decoding.
        model.config.use_cache = True
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.use_cache = True
        model.to(device)
        model.eval()
        return processor, model, device
    except (OSError, ValueError, RuntimeError) as exc:
        raise TrOCRModelError(
            f"Failed to load TrOCR model '{model_id}'. "
            "If this is your first run, ensure you have an active internet connection "
            "to download the model weights from Hugging Face. "
            f"Details: {exc}"
        ) from exc


def _compute_sequence_confidence(
    model: VisionEncoderDecoderModel,
    outputs,
) -> tuple[float | None, float | None, bool]:
    """Compute mean and minimum generated-token probabilities from model scores."""
    scores = getattr(outputs, "scores", None)
    sequences = getattr(outputs, "sequences", None)
    if not scores or sequences is None:
        return None, None, False

    try:
        transition_scores = model.compute_transition_scores(
            sequences,
            scores,
            beam_indices=getattr(outputs, "beam_indices", None),
            normalize_logits=True,
        )
    except Exception:
        return None, None, False

    token_log_probs = transition_scores[0]
    generated_tokens = sequences[0, -len(token_log_probs) :]

    special_ids = {
        tid
        for tid in (
            getattr(model.config, "pad_token_id", None),
            getattr(model.config, "bos_token_id", None),
            getattr(model.config, "eos_token_id", None),
            getattr(model.config, "decoder_start_token_id", None),
        )
        if tid is not None
    }

    valid_probs: list[float] = []
    for tok_id, log_prob in zip(generated_tokens.tolist(), token_log_probs.tolist()):
        if tok_id in special_ids:
            continue
        if not torch.isfinite(torch.tensor(log_prob)):
            continue
        valid_probs.append(float(torch.exp(torch.tensor(log_prob)).item()))

    if not valid_probs:
        return None, None, False

    mean_conf = sum(valid_probs) / len(valid_probs)
    min_conf = min(valid_probs)
    is_low = (mean_conf < CONFIDENCE_MEAN_THRESHOLD) or (min_conf < CONFIDENCE_MIN_TOKEN_THRESHOLD)
    return mean_conf, min_conf, is_low


def recognize_text(
    image: Image.Image,
    processor: TrOCRProcessor,
    model: VisionEncoderDecoderModel,
    device: torch.device,
    gen_config: GenerationConfig | None = None,
    model_id: str = DEFAULT_MODEL_ID,
) -> RecognitionResult:
    """Run TrOCR inference on a preprocessed PIL image and return recognized text."""
    if not isinstance(image, Image.Image):
        raise TrOCRModelError("Expected a PIL.Image.Image for recognition.")

    cfg = gen_config or GenerationConfig()
    rgb_image = image if image.mode == "RGB" else image.convert("RGB")

    try:
        start_time = time.perf_counter()
        pixel_values = processor(images=rgb_image, return_tensors="pt").pixel_values.to(device)

        with torch.inference_mode():
            outputs = model.generate(
                pixel_values,
                max_new_tokens=cfg.max_new_tokens,
                num_beams=cfg.num_beams,
                use_cache=cfg.use_cache,
                return_dict_in_generate=True,
                output_scores=True,
            )

        sequences = getattr(outputs, "sequences", outputs)
        decoded = processor.batch_decode(sequences, skip_special_tokens=True)
        recognized = decoded[0].strip() if decoded else ""
        mean_conf, min_conf, is_low = _compute_sequence_confidence(model, outputs)
        elapsed = time.perf_counter() - start_time

        return RecognitionResult(
            text=recognized,
            inference_seconds=elapsed,
            device=str(device),
            model_id=model_id,
            confidence=mean_conf,
            min_token_confidence=min_conf,
            is_low_confidence=is_low,
        )
    except (ValueError, RuntimeError) as exc:
        raise TrOCRModelError(f"Inference failed: {exc}") from exc


def recognize_multiline_text(
    line_images: list[Image.Image],
    processor: TrOCRProcessor,
    model: VisionEncoderDecoderModel,
    device: torch.device,
    gen_config: GenerationConfig | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    progress_callback: Callable[[int, int], None] | None = None,
) -> MultiLineRecognitionResult:
    """Run TrOCR inference sequentially over top-to-bottom cropped line images."""
    if not line_images:
        raise TrOCRModelError("No line images were provided for multi-line recognition.")

    line_results: list[LineRecognitionItem] = []
    total_seconds = 0.0
    total_lines = len(line_images)

    for idx, line_img in enumerate(line_images, start=1):
        single_result = recognize_text(
            image=line_img,
            processor=processor,
            model=model,
            device=device,
            gen_config=gen_config,
            model_id=model_id,
        )
        total_seconds += single_result.inference_seconds
        line_results.append(
            LineRecognitionItem(
                line_number=idx,
                text=single_result.text,
                inference_seconds=single_result.inference_seconds,
                confidence=single_result.confidence,
                min_token_confidence=single_result.min_token_confidence,
                is_low_confidence=single_result.is_low_confidence,
            )
        )
        if progress_callback is not None:
            progress_callback(idx, total_lines)

    non_empty_lines = [item.text for item in line_results if item.text]
    combined_text = "\n".join(non_empty_lines)

    return MultiLineRecognitionResult(
        lines=line_results,
        combined_text=combined_text,
        total_inference_seconds=total_seconds,
        device=str(device),
        model_id=model_id,
    )
