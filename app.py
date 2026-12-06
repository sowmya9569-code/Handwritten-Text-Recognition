"""Streamlit web application for Handwritten Text Recognition Using Deep Learning."""

from dataclasses import replace
import hashlib
import io
from pathlib import Path

from PIL import Image
import streamlit as st

from src.config import (
    APP_FULL_TITLE,
    NAV_SECTIONS,
    RECOGNITION_MODES,
    SUPPORTED_IMAGE_EXTENSIONS,
    TROCR_MODELS,
    GenerationConfig,
    LineSegmentationConfig,
    PreprocessingConfig,
)
from src.line_segmentation import LineSegmentationResult, segment_text_lines
from src.model import (
    MultiLineRecognitionResult,
    RecognitionResult,
    TrOCRModelError,
    get_device,
    load_trocr_model,
    recognize_multiline_text,
    recognize_text,
)
from src.preprocessing import PreprocessingResult, is_blank_image, pil_to_cv2, preprocess_image
from src.ui import (
    inject_custom_css,
    render_about_page,
    render_brand_header,
    render_home_page,
    render_how_it_works_page,
    render_html,
    render_metric_cards,
    render_navbar,
    render_sample_gallery_section,
    render_section_header,
)
from src.utils import validate_and_load_image

st.set_page_config(
    page_title=APP_FULL_TITLE,
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_cached_trocr_model(model_id: str):
    """Load and cache the TrOCR processor and model across Streamlit reruns."""
    return load_trocr_model(model_id)


def _init_session_state() -> None:
    """Initialize required session state keys safely before widgets render."""
    defaults = {
        "active_nav": "Home",
        "input_method": "Upload Handwritten Image",
        "recognition_mode": "Multi-Line (Paragraph)",
        "uploader_nonce": 0,
        "selected_sample_path": None,
        "replace_notice": False,
        "last_recognition": None,
        "pending_input_method": None,
        "pending_recognition_mode": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    # Apply any pending widget-bound state updates before widgets are instantiated.
    if st.session_state["pending_input_method"] is not None:
        st.session_state["input_method"] = st.session_state["pending_input_method"]
        st.session_state["pending_input_method"] = None

    if st.session_state["pending_recognition_mode"] is not None:
        st.session_state["recognition_mode"] = st.session_state["pending_recognition_mode"]
        st.session_state["pending_recognition_mode"] = None


def _navigate_to(section: str) -> None:
    """Switch active navigation section."""
    if section in NAV_SECTIONS:
        st.session_state["active_nav"] = section


def _select_sample_and_open_recognition(sample_path: Path, recommended_mode: str) -> None:
    """Select a local sample image, set its preview, and switch to Recognition."""
    st.session_state["selected_sample_path"] = str(sample_path)
    st.session_state["pending_input_method"] = "Try with Sample Handwriting"
    if recommended_mode in RECOGNITION_MODES:
        st.session_state["pending_recognition_mode"] = recommended_mode
    st.session_state["last_recognition"] = None
    st.session_state["replace_notice"] = False
    st.session_state["active_nav"] = "Handwriting Recognition"


def _clear_active_image(show_replace_prompt: bool = False) -> None:
    """Reset uploaded, captured, or selected sample image state."""
    st.session_state["selected_sample_path"] = None
    st.session_state["last_recognition"] = None
    st.session_state["uploader_nonce"] += 1
    st.session_state["replace_notice"] = show_replace_prompt
    if show_replace_prompt:
        st.session_state["pending_input_method"] = "Upload Handwritten Image"


def _compute_image_fingerprint(image: Image.Image) -> str:
    """Return a stable short hash for an image to bind cached results to its input."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]


def render_sidebar() -> tuple[str, PreprocessingConfig, LineSegmentationConfig, GenerationConfig]:
    """Render sidebar configuration controls and return selected configs."""
    st.sidebar.header("Model & Pipeline Settings")

    model_ids = list(TROCR_MODELS.keys())
    selected_model = st.sidebar.selectbox(
        "Pretrained TrOCR Model",
        options=model_ids,
        format_func=lambda mid: TROCR_MODELS[mid]["label"],
    )
    st.sidebar.caption(TROCR_MODELS[selected_model]["description"])

    device = get_device()
    st.sidebar.info(f"Active Compute Device: **{str(device).upper()}**")

    st.sidebar.subheader("Core Preprocessing")
    to_grayscale = st.sidebar.checkbox("Convert to Grayscale", value=True)
    denoise = st.sidebar.checkbox("Denoise (Edge-Preserving Bilateral)", value=True)
    enhance_contrast = st.sidebar.checkbox("Normalize Illumination & Contrast", value=True)
    sharpen = st.sidebar.checkbox("Sharpen Strokes (Unsharp Mask)", value=True)

    with st.sidebar.expander("Advanced OpenCV Options", expanded=False):
        deskew = st.checkbox("Auto-Deskew Small Tilt", value=False)
        binarize = st.checkbox(
            "Adaptive Thresholding (Binarize)",
            value=False,
            help="Useful for heavy shadows, though grayscale strokes often work better with TrOCR.",
        )
        min_height = st.slider("Min Crop Height Upscale (px)", min_value=0, max_value=96, value=64, step=16)
        pad_margin = st.slider("White Margin Padding (px)", min_value=0, max_value=48, value=12, step=4)

    with st.sidebar.expander("Line Segmentation Settings (Multi-Line)", expanded=False):
        vertical_padding = st.slider(
            "Vertical Padding per Line (px)",
            min_value=0,
            max_value=20,
            value=4,
            step=1,
            help="Adds small vertical breathing room around each line crop (clamped safely between adjacent lines).",
        )
        horizontal_padding = st.slider("Horizontal Padding per Line (px)", min_value=0, max_value=24, value=8, step=2)
        valley_split_ratio = st.slider(
            "Valley Split Sensitivity",
            min_value=0.10,
            max_value=0.65,
            value=0.35,
            step=0.05,
            help="Higher values split closely spaced or touching lines more aggressively.",
        )
        min_line_height = st.slider("Min Line Height (px)", min_value=6, max_value=40, value=12, step=2)
        min_line_gap = st.slider("Max Vertical Gap Inside Line (px)", min_value=0, max_value=16, value=4, step=1)

    with st.sidebar.expander("Text Generation Settings", expanded=False):
        max_new_tokens = st.slider("Max New Tokens", min_value=16, max_value=128, value=48, step=8)
        num_beams = st.slider(
            "Beam Search Width",
            min_value=1,
            max_value=6,
            value=1,
            step=1,
            help="1 (greedy with KV-cache) is fastest on CPU; 2-4 explores more alternatives at higher latency.",
        )

    pre_cfg = PreprocessingConfig(
        to_grayscale=to_grayscale,
        denoise=denoise,
        enhance_contrast=enhance_contrast,
        sharpen=sharpen,
        binarize=binarize,
        deskew=deskew,
        min_height=min_height,
        pad_margin=pad_margin,
    )
    seg_cfg = LineSegmentationConfig(
        min_line_height=min_line_height,
        min_line_gap=min_line_gap,
        vertical_padding=vertical_padding,
        horizontal_padding=horizontal_padding,
        valley_split_ratio=valley_split_ratio,
        deskew_before_segmentation=deskew,
    )
    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
    )
    return selected_model, pre_cfg, seg_cfg, gen_cfg


def render_image_input_section() -> tuple[Image.Image | None, str, str]:
    """Render drag-and-drop upload, camera photo, and sample selection controls."""
    render_section_header(
        "Handwriting Input",
        "Upload a handwritten image (JPG, JPEG, PNG), take a photo using your camera, or choose a local sample.",
    )

    if st.session_state.get("replace_notice"):
        st.info("Previous image cleared. Upload, capture, or select a replacement image below.")

    col_method, col_mode = st.columns([2, 1.3])
    with col_method:
        input_method = st.radio(
            "Input Method",
            options=["Upload Handwritten Image", "Take Photo", "Try with Sample Handwriting"],
            key="input_method",
            horizontal=True,
        )
    with col_mode:
        st.radio(
            "Recognition Mode",
            options=list(RECOGNITION_MODES),
            key="recognition_mode",
            horizontal=True,
        )

    nonce = st.session_state["uploader_nonce"]
    loaded_image: Image.Image | None = None
    image_name = "handwritten_image"
    source_label = ""

    if input_method == "Upload Handwritten Image":
        with st.container(border=True):
            st.markdown("**Upload Handwritten Image**")
            st.caption("Drag and drop a JPG, JPEG, or PNG file below, or click Browse files.")
            uploaded_file = st.file_uploader(
                "Upload Handwritten Image",
                type=list(SUPPORTED_IMAGE_EXTENSIONS),
                key=f"file_uploader_{nonce}",
                label_visibility="collapsed",
            )
        if uploaded_file is not None:
            try:
                loaded_image = validate_and_load_image(uploaded_file)
                image_name = uploaded_file.name.rsplit(".", 1)[0]
                source_label = f"Uploaded file: {uploaded_file.name}"
            except ValueError as exc:
                st.error(str(exc))
                return None, image_name, ""

    elif input_method == "Take Photo":
        with st.container(border=True):
            st.markdown("**Take Photo**")
            st.caption("Grant browser camera permission when prompted, align your handwritten note, and capture.")
            camera_file = st.camera_input(
                "Take Photo",
                key=f"camera_input_{nonce}",
                label_visibility="collapsed",
            )
        if camera_file is not None:
            try:
                loaded_image = validate_and_load_image(camera_file)
                image_name = "camera_handwriting"
                source_label = "Captured via device camera"
            except ValueError as exc:
                st.error(str(exc))
                return None, image_name, ""

    else:
        selected_str = st.session_state.get("selected_sample_path")
        if selected_str:
            sample_path = Path(selected_str)
            if sample_path.is_file():
                try:
                    loaded_image = validate_and_load_image(sample_path)
                    image_name = sample_path.stem
                    source_label = f"Local sample: {sample_path.name}"
                except ValueError as exc:
                    st.error(str(exc))
                    return None, image_name, ""
        if loaded_image is None:
            render_sample_gallery_section(
                on_select_sample=_select_sample_and_open_recognition,
                key_prefix="inline_gallery",
            )
            return None, image_name, ""

    if loaded_image is not None:
        bar_info, bar_rm, bar_rep, bar_rst = st.columns([2.6, 0.8, 0.8, 1.0])
        with bar_info:
            st.caption(
                f"{source_label} · {loaded_image.width} × {loaded_image.height} px · Mode: {loaded_image.mode}"
            )
        with bar_rm:
            st.button(
                "Remove Image",
                key="btn_remove_image",
                type="secondary",
                width="stretch",
                on_click=_clear_active_image,
                kwargs={"show_replace_prompt": False},
            )
        with bar_rep:
            st.button(
                "Replace Image",
                key="btn_replace_image",
                type="secondary",
                width="stretch",
                on_click=_clear_active_image,
                kwargs={"show_replace_prompt": True},
            )
        with bar_rst:
            st.button(
                "Reset / Clear",
                key="btn_reset_session_top",
                type="secondary",
                width="stretch",
                on_click=_clear_active_image,
                kwargs={"show_replace_prompt": False},
            )

    return loaded_image, image_name, source_label


    saved = st.session_state.get("last_recognition")
    if saved and saved.get("signature") == run_signature:
        result: RecognitionResult = saved["result"]
        render_section_header(
            "Results Dashboard",
            "Single-line recognition output and performance summary.",
            margin_top="1rem",
        )
        conf_display = f"{result.confidence:.1%}" if result.confidence is not None else "N/A"
        if not result.text:
            rec_status = "Empty Output"
        elif result.is_low_confidence:
            rec_status = "Completed (Review)"
        else:
            rec_status = "Completed"

        render_metric_cards(
            [
                ("Recognition Status", rec_status),
                ("Detected Lines", "1"),
                ("Confidence Score", conf_display),
                ("Total Processing Time", f"{result.inference_seconds:.2f} s"),
            ]
        )
        st.caption(f"Model: `{result.model_id}` · Compute Device: `{result.device.upper()}`")

        render_html("<div style='height:0.75rem'></div>")
        if result.text:
            st.text_area("Extracted Text", value=result.text, height=110)
            with st.expander("Copy Plain Text", expanded=False):
                st.code(result.text, language=None)
            if result.is_low_confidence and result.confidence is not None:
                st.warning(
                    f"Low recognition confidence (mean token prob: {result.confidence:.0%}, "
                    f"min token: {result.min_token_confidence:.0%}). Please verify against the original image."
                )
            act_dl, act_rst, _ = st.columns([1.6, 1.2, 2.2])
            with act_dl:
                st.download_button(
                    label="Download Recognized Text (.txt)",
                    data=result.text,
                    file_name=f"{image_name}_recognized.txt",
                    mime="text/plain",
                    type="primary",
                    width="stretch",
                )
            with act_rst:
                st.button(
                    "Reset / Clear Session",
                    key="btn_reset_single_result",
                    type="secondary",
                    width="stretch",
                    on_click=_clear_active_image,
                    kwargs={"show_replace_prompt": False},
                )
        else:
            st.warning("The model returned an empty string. Try adjusting preprocessing or cropping closer to the text.")


def _render_multi_line_workspace(
    loaded_image: Image.Image,
    image_name: str,
    model_id: str,
    pre_cfg: PreprocessingConfig,
    seg_cfg: LineSegmentationConfig,
    gen_cfg: GenerationConfig,
) -> None:
    """Segment lines, preview line crops, run TrOCR per line, and show Results Dashboard."""
    try:
        segmentation: LineSegmentationResult = segment_text_lines(loaded_image, seg_cfg)
    except ValueError as exc:
        st.error(f"Line segmentation failed: {exc}")
        return

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown("**Original Image Preview**")
            st.image(loaded_image, width="stretch")
    with col2:
        with st.container(border=True):
            st.markdown("**Detected Text Lines (OpenCV Segmentation)**")
            st.image(segmentation.annotated_image, width="stretch")
            st.caption(segmentation.message)

    if segmentation.is_blank or not segmentation.lines:
        st.warning(segmentation.message)
        return

    if segmentation.is_uncertain and segmentation.warnings:
        for warn_msg in segmentation.warnings:
            st.warning(f"Segmentation notice: {warn_msg}")

    per_line_pre_cfg = replace(pre_cfg, deskew=False) if seg_cfg.deskew_before_segmentation else pre_cfg
    preprocessed_crops: list[PreprocessingResult] = [
        preprocess_image(line.crop_image, per_line_pre_cfg) for line in segmentation.lines
    ]

    with st.container(border=True):
        st.markdown(f"**Detected Handwritten Line Crops ({len(segmentation.lines)} lines, top-to-bottom)**")
        st.caption(
            "Verify each crop contains only one handwritten line before recognition. "
            "Per-line preprocessing: " + " → ".join(preprocessed_crops[0].steps_applied)
        )
        for line, pre_res in zip(segmentation.lines, preprocessed_crops):
            c_label, c_img = st.columns([1, 4])
            with c_label:
                st.markdown(f"**Line {line.index}**")
                st.caption(f"y={line.bbox.y}..{line.bbox.y + line.bbox.height} ({line.bbox.width} × {line.bbox.height} px)")
            with c_img:
                st.image(pre_res.processed_image, width="content")

    run_signature = (
        _compute_image_fingerprint(loaded_image),
        "Multi-Line",
        model_id,
        pre_cfg,
        seg_cfg,
        gen_cfg,
    )

    if st.button("Recognize Handwritten Text", key="btn_recognize_multi", type="primary"):
        try:
            with st.spinner(f"Loading '{model_id}' (cached after first load)..."):
                processor, model, device = get_cached_trocr_model(model_id)

            progress_bar = st.progress(0, text=f"Recognizing line 0 of {len(preprocessed_crops)}...")

            def on_progress(completed: int, total: int) -> None:
                progress_bar.progress(
                    completed / total,
                    text=f"Recognizing line {completed} of {total}...",
                )

            multi_result = recognize_multiline_text(
                line_images=[pre.processed_image for pre in preprocessed_crops],
                processor=processor,
                model=model,
                device=device,
                gen_config=gen_cfg,
                model_id=model_id,
                progress_callback=on_progress,
            )
            progress_bar.empty()

            st.session_state["last_recognition"] = {
                "signature": run_signature,
                "mode": "Multi-Line",
                "result": multi_result,
                "segmentation": segmentation,
                "preprocessed_crops": preprocessed_crops,
            }
        except TrOCRModelError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            st.error(f"An unexpected error occurred during multi-line recognition: {exc}")
            return

    saved = st.session_state.get("last_recognition")
    if saved and saved.get("signature") == run_signature:
        multi_result: MultiLineRecognitionResult = saved["result"]
        saved_crops: list[PreprocessingResult] = saved["preprocessed_crops"]

        conf_values = [item.confidence for item in multi_result.lines if item.confidence is not None]
        avg_conf = f"{(sum(conf_values) / len(conf_values)):.1%}" if conf_values else "N/A"
        low_conf_lines = [item.line_number for item in multi_result.lines if item.is_low_confidence]
        if not multi_result.combined_text:
            rec_status = "Empty Output"
        elif low_conf_lines:
            rec_status = "Completed (Review)"
        else:
            rec_status = "Completed"

        render_section_header(
            "Results Dashboard",
            "Combined paragraph transcription, line-by-line outputs, and confidence diagnostics.",
            margin_top="1rem",
        )

        render_metric_cards(
            [
                ("Recognition Status", rec_status),
                ("Total Detected Lines", str(len(multi_result.lines))),
                ("Average Confidence", avg_conf),
                ("Total Processing Time", f"{multi_result.total_inference_seconds:.2f} s"),
            ]
        )
        st.caption(f"Model: `{multi_result.model_id}` · Compute Device: `{multi_result.device.upper()}`")

        if low_conf_lines:
            st.warning(
                f"Low confidence detected on line(s): {', '.join(str(n) for n in low_conf_lines)}. "
                "Please review the line-by-line results below."
            )

        render_html("<div style='height:0.75rem'></div>")
        if multi_result.combined_text:
            st.text_area(
                "Extracted Text",
                value=multi_result.combined_text,
                height=max(120, min(320, len(multi_result.lines) * 38)),
            )
            with st.expander("Copy Plain Text", expanded=False):
                st.code(multi_result.combined_text, language=None)
            act_dl, act_rst, _ = st.columns([1.6, 1.2, 2.2])
            with act_dl:
                st.download_button(
                    label="Download Recognized Text (.txt)",
                    data=multi_result.combined_text,
                    file_name=f"{image_name}_recognized.txt",
                    mime="text/plain",
                    type="primary",
                    width="stretch",
                )
            with act_rst:
                st.button(
                    "Reset / Clear Session",
                    key="btn_reset_multi_result",
                    type="secondary",
                    width="stretch",
                    on_click=_clear_active_image,
                    kwargs={"show_replace_prompt": False},
                )
        else:
            st.warning(
                "All detected lines returned empty text. Try adjusting preprocessing or line segmentation settings."
            )

        st.subheader("Line-by-Line Recognition Results")
        for pre_res, item in zip(saved_crops, multi_result.lines):
            with st.container(border=True):
                conf_badge = (
                    f"<span class='htr-pill htr-pill-teal'>Confidence: {item.confidence:.0%}</span>"
                    if item.confidence is not None
                    else ""
                )
                render_html(
                    f"**Line {item.line_number}** &nbsp; "
                    f"<span class='htr-pill'>Time: {item.inference_seconds:.2f} s</span> &nbsp; "
                    f"{conf_badge}"
                )
                col_crop, col_text = st.columns([2, 3])
                with col_crop:
                    st.image(pre_res.processed_image, caption=f"Detected Line {item.line_number} Crop", width="content")
                with col_text:
                    if item.text:
                        st.markdown(f"**Recognized Output:** `{item.text}`")
                    else:
                        st.markdown("**Recognized Output:** *(empty output)*")
                    if item.is_low_confidence and item.confidence is not None:
                        st.warning(
                            f"Low confidence (mean: {item.confidence:.0%}, "
                            f"min token: {item.min_token_confidence:.0%})"
                        )


def render_recognition_page(
    model_id: str,
    pre_cfg: PreprocessingConfig,
    seg_cfg: LineSegmentationConfig,
    gen_cfg: GenerationConfig,
) -> None:
    """Render the Handwriting Recognition workspace."""
    loaded_image, image_name, _ = render_image_input_section()

    if loaded_image is None:
        st.info("Upload an image, capture a photo, or select a sample from 'Try with Sample Handwriting' to begin.")
        return

    if st.session_state["recognition_mode"] == "Single-Line":
        _render_single_line_workspace(loaded_image, image_name, model_id, pre_cfg, gen_cfg)
    else:
        _render_multi_line_workspace(loaded_image, image_name, model_id, pre_cfg, seg_cfg, gen_cfg)


def main() -> None:
    """Run the Streamlit Handwritten Text Recognition web application."""
    _init_session_state()
    inject_custom_css()

    device_label = f"Device: {str(get_device()).upper()}"
    render_brand_header(device_label)
    render_navbar(st.session_state["active_nav"], _navigate_to)

    model_id, pre_cfg, seg_cfg, gen_cfg = render_sidebar()

    active = st.session_state["active_nav"]
    if active == "Home":
        render_home_page(_navigate_to)
    elif active == "Handwriting Recognition":
        render_recognition_page(model_id, pre_cfg, seg_cfg, gen_cfg)
    elif active == "Sample Gallery":
        render_sample_gallery_section(
            on_select_sample=_select_sample_and_open_recognition,
            key_prefix="page_gallery",
        )
    elif active == "How It Works":
        render_how_it_works_page()
    elif active == "About Project":
        render_about_page()


if __name__ == "__main__":
    main()
