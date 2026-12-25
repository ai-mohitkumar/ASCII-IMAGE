# AsciiVerse

Turn any **photo, video, or live webcam clip** into crisp, high-resolution animated **ASCII art** images (`PNG`), videos (`H.264 MP4` with original audio), and plain-text frame streams (`.txt`).

Designed to be simple and intuitive for anyone — upload a file, pick a look, flip between **Black** and **White** backgrounds, and download in one click.

---

## Features

- **Inputs:**
  - Photos: `JPG`, `PNG`, `WEBP`
  - Videos: `MP4`, `MOV`, `AVI`, `MKV`, `WEBM` (streaming frame-by-frame — low RAM usage)
  - Webcam: instant browser photo capture, **real-time ASCII browser video recorder** (records directly from the live ASCII canvas!), and local OpenCV direct capture
- **Curated Looks & Backgrounds:**
  - One-click **Black / White background switch** in the sidebar
  - Looks: **Silver Film (Default)**, **Grey Studio**, **Black Ink on Paper**, **Matrix Green**, **Warm Amber**
  - Additional grey gradients & color themes under **Advanced settings**
- **High-Resolution ASCII Quality:**
  - **Smart directional contour strokes** (`/ \ | -`) along hair, jawline, eyes, collar, tie, and lapels
  - **Deterministic 4×4 Bayer ordered dithering** for smooth shading with zero video flicker
  - **2× supersampled glyph atlas** with `LANCZOS` downsampling
  - Export up to **4K (`2160 × 3840`)**, **Full HD (`1080 × 1920`, `1920 × 1080`)**, **Square HD/QHD**, or **Match Original Shape**
- **8 Motion Modes (+ optional smooth blend):**
  Subtle Flicker (`Terminal Animation`), Matrix Rain (`Matrix Reveal`), Laser Scan (`Scanning Effect`), Slow Zoom (`Cinematic Zoom`), Eye Focus (`Eye Tracking Effect`), Gentle Wave (`Wave Distortion`), Digital Glitch (`Glitch Effect`), and Fade In Reveal (`Random Character Reveal`)
- **Exports:**
  - **MP4 Video (H.264 `libx264`, `yuv420p`, `+faststart`)** with optional original audio preservation
  - **Full-Resolution PNG Image**
  - **Plain-Text ASCII (`.txt`)** frame sequence

---

## Project Structure

```text
ascii_motion_studio/
├── app.py                  # Streamlit web application
├── ascii_engine.py         # Adaptive ASCII converter, contour strokes & Bayer dithering
├── animation_engine.py     # 8 deterministic animation modes + smooth transitions
├── effects.py              # Black/White/Grey backgrounds, color themes, scanlines & glow
├── renderer.py             # 2x supersampled Pillow + NumPy glyph-atlas HD renderer
├── face_detector.py        # Face/eye detection & subject segmentation (MediaPipe/OpenCV/fallback)
├── body_detector.py        # Full-body silhouette detection
├── video_processor.py      # Streaming decoder, webcam capture, FFmpeg H.264 & .txt exporter
├── samples/                # Built-in verified demo photo, video & outputs
├── .streamlit/config.toml  # Dark minimalist theme configuration
├── requirements.txt        # Cloud-safe Python dependencies (opencv-python-headless)
├── packages.txt            # System packages for Streamlit Community Cloud (ffmpeg, DejaVu Mono)
├── Dockerfile              # Production container image
├── .gitignore              # Keeps outputs/, caches, and virtualenvs out of Git
└── LICENSE                 # MIT License
```

---

## Run Locally (Windows / macOS / Linux)

```bash
git clone <your-repo-url>
cd ascii_motion_studio

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

*(On Windows, if `python` opens the Microsoft Store, use `py -3.12` instead.)*

---

## Deploy Publicly

### Option 1: Streamlit Community Cloud (Free & Fastest)
1. Push this folder to a **public GitHub repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, pick your repository & branch, set **Main file path** to `app.py`.
4. Click **Deploy** — Streamlit Cloud automatically installs `packages.txt` (`ffmpeg`, `fonts-dejavu-core`) and `requirements.txt`.

### Option 2: Docker (Render / Railway / Hugging Face Spaces / Fly.io)
```bash
docker build -t ascii-motion-studio .
docker run -p 8501:8501 ascii-motion-studio
```

---

## Push to GitHub

```bash
cd ascii_motion_studio
git init
git add .
git commit -m "Initial release: AsciiVerse"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

---

## Notes & Troubleshooting

- **Live browser camera recording:** Requires `localhost` or `HTTPS` and camera permission in Chrome, Edge, Firefox, or Safari. Embedded preview panes often block live `getUserMedia` — open the app URL directly in your browser.
- **Desktop OpenCV camera capture:** Only accesses a camera connected to the machine running Python (for public cloud deployments, use the built-in browser recorder/snapshot instead).
- **Privacy:** Uploaded media and rendered files are processed locally in-session (`outputs/` is ignored by Git).

---

## License

MIT License — see [LICENSE](LICENSE).
