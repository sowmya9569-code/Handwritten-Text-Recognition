"""UI styling, SVG brand header, and informational section renderers."""

from pathlib import Path
import textwrap
from typing import Callable

import streamlit as st

from src.config import APP_FULL_TITLE, APP_SUBTITLE, APP_TITLE, NAV_SECTIONS
from src.utils import get_sample_gallery_entries

BRAND_LOGO_SVG = textwrap.dedent(
    """
    <svg width="44" height="44" viewBox="0 0 44 44" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
    <defs>
    <linearGradient id="htrGrad" x1="0" y1="0" x2="44" y2="44" gradientUnits="userSpaceOnUse">
    <stop offset="0%" stop-color="#0284C7"/>
    <stop offset="100%" stop-color="#0D9488"/>
    </linearGradient>
    </defs>
    <rect x="2" y="2" width="40" height="40" rx="10" fill="url(#htrGrad)"/>
    <path d="M12 16H25M12 22H21M12 28H18" stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round"/>
    <path d="M29.8 14.5L32.5 17.2L23.5 26.2L19.8 27.2L20.8 23.5L29.8 14.5Z" fill="#FFFFFF"/>
    </svg>
    """
).strip()


def render_html(html: str) -> None:
    """Render HTML in Streamlit safely without CommonMark 4-space code-block issues."""
    dedented = textwrap.dedent(html).strip()
    flush_left = "\n".join(line.lstrip() for line in dedented.splitlines())
    st.markdown(flush_left, unsafe_allow_html=True)


def inject_custom_css() -> None:
    """Inject clean white and soft blue/teal SaaS dashboard styling."""
    render_html(
        """
        <style>
        /* Leave clear breathing room below Streamlit's fixed top toolbar so titles never clip */
        .block-container {
            padding-top: 3.75rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1220px;
        }
        .htr-brand-bar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 1.15rem 1.4rem;
            background: linear-gradient(135deg, #FFFFFF 0%, #F0F9FF 58%, #F0FDFA 100%);
            border: 1px solid #BAE6FD;
            border-radius: 14px;
            margin-top: 0.25rem;
            margin-bottom: 1rem;
            overflow: visible;
            box-shadow: 0 2px 12px rgba(2, 132, 199, 0.06);
        }
        .htr-brand-left {
            display: flex;
            align-items: center;
            gap: 0.95rem;
            overflow: visible;
        }
        .htr-brand-title {
            font-size: 1.5rem;
            font-weight: 750;
            color: #0F172A;
            margin: 0;
            padding-top: 0.05rem;
            line-height: 1.35;
            letter-spacing: -0.015em;
        }
        .htr-brand-sub {
            font-size: 0.89rem;
            color: #475569;
            margin: 0.2rem 0 0 0;
            line-height: 1.4;
        }
        .htr-badges {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.45rem;
        }
        .htr-pill {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            font-size: 0.76rem;
            font-weight: 600;
            color: #0369A1;
            background: #E0F2FE;
            border: 1px solid #BAE6FD;
            border-radius: 999px;
            white-space: nowrap;
        }
        .htr-pill-teal {
            color: #0F766E;
            background: #CCFBF1;
            border-color: #99F6E4;
        }
        .htr-hero {
            background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 55%, #ECFDF5 100%);
            border: 1px solid #CBD5E1;
            border-radius: 16px;
            padding: 2rem 2rem 1.85rem 2rem;
            margin: 0.65rem 0 1.25rem 0;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
        }
        .htr-hero h1 {
            font-size: 2.05rem;
            font-weight: 750;
            color: #0F172A;
            margin: 0.7rem 0 0.65rem 0;
            line-height: 1.24;
            letter-spacing: -0.02em;
        }
        .htr-hero p {
            font-size: 1.02rem;
            color: #334155;
            max-width: 780px;
            line-height: 1.58;
            margin-bottom: 0;
        }
        .htr-card {
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #0284C7;
            border-radius: 12px;
            padding: 1.25rem 1.3rem;
            min-height: 148px;
            height: 100%;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
            transition: box-shadow 0.15s ease, border-color 0.15s ease;
        }
        .htr-card:hover {
            box-shadow: 0 6px 16px rgba(2, 132, 199, 0.08);
            border-color: #BAE6FD;
        }
        .htr-card h4 {
            color: #0F172A;
            font-size: 1.03rem;
            font-weight: 650;
            margin: 0 0 0.45rem 0;
            line-height: 1.3;
        }
        .htr-card p {
            color: #475569;
            font-size: 0.91rem;
            line-height: 1.55;
            margin: 0;
        }
        .htr-section-header {
            margin: 0.5rem 0 0.9rem 0;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .htr-section-header h2 {
            font-size: 1.35rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
            line-height: 1.3;
        }
        .htr-section-header p {
            font-size: 0.9rem;
            color: #64748B;
            margin: 0.25rem 0 0 0;
        }
        .htr-metric-box {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0284C7;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
        }
        .htr-metric-label {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
        }
        .htr-metric-val {
            font-size: 1.15rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.15rem;
        }
        /* Clean primary & secondary buttons with subtle hover transitions */
        div[data-testid="stButton"] > button {
            transition: all 0.15s ease;
            border-radius: 9px;
        }
        div[data-testid="stButton"] > button[kind="primary"] {
            background: linear-gradient(135deg, #0284C7 0%, #0D9488 100%);
            border: none;
            color: #FFFFFF;
            font-weight: 600;
            box-shadow: 0 2px 6px rgba(2, 132, 199, 0.22);
        }
        div[data-testid="stButton"] > button[kind="primary"]:hover {
            filter: brightness(1.05);
            box-shadow: 0 4px 10px rgba(2, 132, 199, 0.28);
        }
        div[data-testid="stButton"] > button[kind="secondary"] {
            border: 1px solid #CBD5E1;
            background: #FFFFFF;
            color: #1E293B;
            font-weight: 500;
        }
        div[data-testid="stButton"] > button[kind="secondary"]:hover {
            border-color: #38BDF8;
            background: #F0F9FF;
            color: #0369A1;
        }
        /* Sidebar spacing polish */
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem !important;
        }
        @media (max-width: 768px) {
            .htr-brand-bar {
                flex-direction: column;
                align-items: flex-start;
            }
            .htr-hero {
                padding: 1.25rem;
            }
            .htr-hero h1 {
                font-size: 1.55rem;
            }
        }
        </style>
        """
    )


def render_brand_header(device_label: str) -> None:
    """Render the top logo, title, and runtime status pills."""
    render_html(
        f"""
        <div class="htr-brand-bar">
        <div class="htr-brand-left">
        {BRAND_LOGO_SVG}
        <div>
        <p class="htr-brand-title">{APP_TITLE}</p>
        <p class="htr-brand-sub">{APP_SUBTITLE}</p>
        </div>
        </div>
        <div class="htr-badges">
        <span class="htr-pill">PyTorch · TrOCR · OpenCV</span>
        <span class="htr-pill htr-pill-teal">{device_label}</span>
        </div>
        </div>
        """
    )


def render_section_header(title: str, subtitle: str, margin_top: str = "0.5rem") -> None:
    """Render a consistent section header with bottom divider."""
    render_html(
        f"""
        <div class="htr-section-header" style="margin-top:{margin_top};">
        <h2>{title}</h2>
        <p>{subtitle}</p>
        </div>
        """
    )


def render_metric_cards(cards: list[tuple[str, str]]) -> None:
    """Render a responsive row of styled dashboard metric cards."""
    cols = st.columns(len(cards))
    for col, (label, value) in zip(cols, cards):
        with col:
            render_html(
                f"""
                <div class="htr-metric-box">
                <div class="htr-metric-label">{label}</div>
                <div class="htr-metric-val">{value}</div>
                </div>
                """
            )


def render_navbar(active_section: str, on_navigate: Callable[[str], None]) -> None:
    """Render horizontal navigation buttons using single-pass on_click callbacks."""
    cols = st.columns(len(NAV_SECTIONS))
    for col, section in zip(cols, NAV_SECTIONS):
        with col:
            btn_type = "primary" if active_section == section else "secondary"
            st.button(
                section,
                key=f"nav_{section}",
                type=btn_type,
                width="stretch",
                on_click=on_navigate,
                args=(section,),
            )


def render_home_page(on_navigate: Callable[[str], None]) -> None:
    """Render the landing Home page with overview cards and instant CTA navigation."""
    render_html(
        f"""
        <div class="htr-hero">
        <span class="htr-pill">Final-Year Deep Learning Mini Project</span>
        <h1>{APP_FULL_TITLE}</h1>
        <p>
        Convert single-line notes and multi-line handwritten paragraphs into editable digital text
        using OpenCV line segmentation and Hugging Face's pretrained TrOCR Transformer architecture,
        optimized for local Windows 11 CPU execution.
        </p>
        </div>
        """
    )

    cta1, cta2, _ = st.columns([1.4, 1.4, 2.2])
    with cta1:
        st.button(
            "Open Handwriting Recognition",
            key="cta_open_recognition",
            type="primary",
            width="stretch",
            on_click=on_navigate,
            args=("Handwriting Recognition",),
        )
    with cta2:
        st.button(
            "Try with Sample Handwriting",
            key="cta_open_gallery",
            type="secondary",
            width="stretch",
            on_click=on_navigate,
            args=("Sample Gallery",),
        )

    render_html("<div style='height:1rem'></div>")

    c1, c2, c3 = st.columns(3)
    with c1:
        render_html(
            """
            <div class="htr-card">
            <h4>1. Upload or Capture</h4>
            <p>Drag and drop JPG, JPEG, or PNG images, capture directly with your device camera, or pick from 9 curated local samples.</p>
            </div>
            """
        )
    with c2:
        render_html(
            """
            <div class="htr-card">
            <h4>2. OpenCV Line Segmentation</h4>
            <p>Illumination-normalized thresholding and horizontal projection profiles isolate individual handwritten lines top-to-bottom.</p>
            </div>
            """
        )
    with c3:
        render_html(
            """
            <div class="htr-card">
            <h4>3. TrOCR Inference &amp; Export</h4>
            <p>CPU-optimized Transformer decoding extracts text per line with token confidence metrics and one-click TXT export.</p>
            </div>
            """
        )


def render_sample_gallery_section(
    on_select_sample: Callable[[Path, str], None],
    key_prefix: str = "gallery",
) -> None:
    """Render the 'Try with Sample Handwriting' clickable card gallery."""
    render_section_header(
        "Try with Sample Handwriting",
        "Select any local sample below to load its preview and run live TrOCR recognition.",
    )

    entries = get_sample_gallery_entries()
    if not entries:
        st.warning("No sample images found in `sample_images/`.")
        return

    for row_start in range(0, len(entries), 3):
        row_items = entries[row_start : row_start + 3]
        cols = st.columns(3)
        for col, (sample_path, meta) in zip(cols, row_items):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{meta.title}**")
                    render_html(f"<span class='htr-pill'>{meta.category}</span>")
                    st.image(str(sample_path), width="stretch")
                    st.caption(meta.description)
                    st.button(
                        "Select Sample",
                        key=f"{key_prefix}_select_{sample_path.name}",
                        type="secondary",
                        width="stretch",
                        on_click=on_select_sample,
                        args=(sample_path, meta.recommended_mode),
                    )


def render_how_it_works_page() -> None:
    """Render the technical architecture walkthrough page."""
    render_section_header(
        "How It Works",
        "End-to-end computer vision and Transformer OCR pipeline.",
    )

    steps = [
        (
            "Stage 1 · Input Acquisition &amp; Validation",
            "Images uploaded via drag-and-drop, captured through browser camera permission, or chosen from the local sample gallery are validated with Pillow and EXIF-transposed so rotated mobile photos orient upright.",
        ),
        (
            "Stage 2 · OpenCV Line Segmentation (Multi-Line Mode)",
            "Grayscale background illumination is normalized before combining adaptive Gaussian and Otsu thresholding. Smoothed horizontal projection profiles detect line bands, split touching lines at deep projection valleys, and clamp vertical padding at inter-line midpoints.",
        ),
        (
            "Stage 3 · Stroke-Preserving Preprocessing",
            "Each line crop undergoes edge-preserving bilateral denoising, illumination-normalized contrast stretching, unsharp stroke sharpening, and minimum-height cubic upscaling (64 px) so thin characters remain crisp when resized to TrOCR's 384×384 input.",
        ),
        (
            "Stage 4 · TrOCR Inference &amp; Confidence Scoring",
            "A VisionEncoderDecoderModel (ViT encoder + RoBERTa decoder) runs on CPU with torch.inference_mode(), KV-caching (use_cache=True), and resource caching (@st.cache_resource). Per-token transition probabilities compute confidence scores and flag uncertain lines.",
        ),
    ]

    cols = st.columns(2)
    for idx, (title, body) in enumerate(steps):
        with cols[idx % 2]:
            render_html(
                f"""
                <div class="htr-card" style="margin-bottom: 0.9rem;">
                <h4>{title}</h4>
                <p>{body}</p>
                </div>
                """
            )


def render_about_page() -> None:
    """Render the About Project documentation page."""
    render_section_header(
        "About Project",
        "Academic mini-project summary, technology stack, and operating notes.",
    )

    col_left, col_right = st.columns(2)
    with col_left:
        render_html(
            """
            <div class="htr-card">
            <h4>Project Overview</h4>
            <p>
            <strong>Handwritten Text Recognition Using Deep Learning</strong> demonstrates how
            classical OpenCV document image processing pairs with Transformer-based OCR
            (Microsoft TrOCR) to transcribe both isolated lines and multi-line handwritten notes
            on standard Windows 11 CPU hardware.
            </p>
            <br/>
            <p>
            Every prediction is computed live by the neural network without hardcoded sample
            outputs or post-hoc word guessing, and low-confidence tokens are surfaced transparently.
            </p>
            </div>
            """
        )
    with col_right:
        render_html(
            """
            <div class="htr-card">
            <h4>Technology Stack</h4>
            <p>
            <strong>Language:</strong> Python 3.13<br/>
            <strong>Deep Learning:</strong> PyTorch (CPU) &amp; Hugging Face Transformers<br/>
            <strong>Pretrained Models:</strong> microsoft/trocr-base-handwritten &amp; trocr-small-handwritten<br/>
            <strong>Computer Vision:</strong> OpenCV &amp; Pillow<br/>
            <strong>Web Interface:</strong> Streamlit
            </p>
            </div>
            """
        )
