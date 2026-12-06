# Handwritten Text Recognition Using Deep Learning

A polished, beginner-friendly Deep Learning web application that recognizes **single-line** and **multi-line (paragraph)** handwritten text using **PyTorch**, **Hugging Face TrOCR** (`microsoft/trocr-base-handwritten` / `microsoft/trocr-small-handwritten`), **OpenCV**, and **Streamlit**.

---

## Key Features

- **5-Section Web Interface:** Organized into **Home**, **Handwriting Recognition**, **Sample Gallery**, **How It Works**, and **About Project** with a clean white and soft blue/teal theme (`.streamlit/config.toml`).
- **Flexible Image Input:**
  - Drag-and-drop **Upload Handwritten Image** (`JPG`, `JPEG`, `PNG`).
  - **Take Photo** directly using the device camera (with browser camera permission).
  - **Try with Sample Handwriting** gallery featuring 9 locally stored sample images across single-line, two-line, three-line, four-line, cursive, print, and closely spaced handwriting styles.
  - Built-in **Remove Image** and **Replace Image** controls.
- **OpenCV Line Segmentation & Preprocessing:**
  - Illumination-normalized thresholding + smoothed horizontal projection profiles + peak-and-valley splitting (`src/line_segmentation.py`) to detect and crop stacked lines top-to-bottom.
  - Stroke-preserving preprocessing (`src/preprocessing.py`): edge-preserving bilateral denoising, illumination-normalized contrast stretching, unsharp stroke sharpening, and minimum-height cubic upscaling.
- **CPU-Optimized TrOCR Inference & Results Dashboard:**
  - Cached model loading (`@st.cache_resource`), `torch.inference_mode()`, KV-caching (`use_cache=True`), and CPU thread tuning.
  - Displays original image, preprocessed / detected-lines image, line crop previews, extracted text, line-by-line results, token confidence scores, low-confidence warnings, total processing time, and **Download Recognized Text (.txt)**.

---

## Project Structure

```text
Handwritten_Text_Recognition/
├── .streamlit/
│   └── config.toml          # Light white & soft blue/teal Streamlit theme
├── app.py                   # Redesigned Streamlit web application
├── requirements.txt         # CPU-compatible Python dependencies
├── README.md                # Setup and usage documentation
├── src/
│   ├── __init__.py          # Package exports
│   ├── config.py            # Model IDs, gallery metadata, and config dataclasses
│   ├── line_segmentation.py # OpenCV top-to-bottom line detection and cropping
│   ├── model.py             # TrOCR loading, CPU runtime tuning, confidence & inference
│   ├── preprocessing.py     # OpenCV image preprocessing and blank-image helpers
│   ├── ui.py                # Custom CSS, SVG brand header, navbar, and static pages
│   └── utils.py             # Image validation and sample gallery discovery helpers
├── sample_images/           # 9 local single-line and multi-line sample PNGs
└── tests/
    └── test_pipeline.py     # Unit tests for preprocessing, segmentation, and gallery
```

---

## Windows 11 Setup & Running Instructions

Open **PowerShell** inside the project folder (`Handwritten_Text_Recognition`):

```powershell
# 1. Create and activate virtual environment (first time only)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install CPU-compatible dependencies (first time only)
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Launch the web application
streamlit run app.py
```

Streamlit will start a local server (typically `http://localhost:8501`).

---

## Running Verification Tests

With `.venv` activated:

```powershell
python -m unittest discover -s tests -v
```
