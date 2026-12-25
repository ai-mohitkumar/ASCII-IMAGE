"""AsciiVerse — Natural, effortless creative ASCII art & video studio.

Turns any photo, video, or webcam clip into crisp, high-resolution ASCII art
images (PNG), videos (H.264 MP4 with original audio), and plain text (.txt).
"""

from __future__ import annotations

import inspect
import os
import sys
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Optional

# Ensure sibling modules resolve cleanly even when launched from a parent directory
# (e.g. `streamlit run ascii_motion_studio/app.py` on Streamlit Community Cloud).
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from animation_engine import ANIMATION_MODES, AnimationConfig
from ascii_engine import PALETTES, AsciiConfig
from effects import BACKGROUND_STYLES, COLOR_THEMES, EffectsConfig
from renderer import OUTPUT_PRESETS, resolve_output_size
from video_processor import (
    AsciiMotionPipeline,
    ExportSettings,
    MediaValidationError,
    detect_available_camera,
    detect_ffmpeg,
    inspect_media,
    load_image_rgb,
    read_video_frame_at,
    record_webcam_clip,
)

SAMPLES_DIR = APP_DIR / "samples"
SAMPLE_IMAGE_PATH = SAMPLES_DIR / "sample_portrait.jpg"
DEMO_PHOTO_OUT = SAMPLES_DIR / "demo_output_photo.png"
DEMO_VIDEO_IN = SAMPLES_DIR / "demo_input_video.mp4"
DEMO_VIDEO_OUT = SAMPLES_DIR / "demo_output_video.mp4"
DEMO_VIDEO_TXT = SAMPLES_DIR / "demo_output_video_ascii.txt"
OUTPUT_DIR = APP_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Plain-English curated looks so anyone gets great results immediately
LOOKS = {
    "Silver Film (Default)": {
        "note": "Classic silver, grey & black with fine scanlines.",
        "bg": "Deep Reel Black (#060606)",
        "theme": "Reel Silver B&W (Reference)",
        "palette": "Calibrated Portrait (Smooth)",
        "polarity": "bright_on_dark",
        "cols": 156,
        "density": 1.08,
        "edge": 0.28,
        "contrast": 1.24,
        "dither": 0.045,
        "dir_edges": True,
        "scan": 0.26,
        "glow": 0.16,
        "noise": 0.015,
        "crt": True,
        "anim": "Terminal Animation",
    },
    "Grey Studio": {
        "note": "White letters over a soft grey gradient backdrop.",
        "bg": "Grey Studio (Black–Grey–White)",
        "theme": "Monochrome Silver (White/Grey)",
        "palette": "Detailed Portrait (70 chars)",
        "polarity": "adaptive_portrait",
        "cols": 164,
        "density": 1.06,
        "edge": 0.30,
        "contrast": 1.22,
        "dither": 0.04,
        "dir_edges": True,
        "scan": 0.12,
        "glow": 0.18,
        "noise": 0.015,
        "crt": True,
        "anim": "Eye Tracking Effect",
    },
    "Black Ink on Paper": {
        "note": "Clean dark letters on soft white & light grey.",
        "bg": "Soft Light Grey & White",
        "theme": "Charcoal Ink (Black on Light)",
        "palette": "Detailed Portrait (70 chars)",
        "polarity": "dark_ink",
        "cols": 172,
        "density": 1.06,
        "edge": 0.30,
        "contrast": 1.24,
        "dither": 0.04,
        "dir_edges": True,
        "scan": 0.0,
        "glow": 0.0,
        "noise": 0.01,
        "crt": False,
        "anim": "Terminal Animation",
    },
    "Matrix Green": {
        "note": "Classic green falling code on pure black.",
        "bg": "Classic Pure Black",
        "theme": "Matrix Green",
        "palette": "Classic (@#$%&*+=-:. )",
        "polarity": "adaptive_portrait",
        "cols": 144,
        "density": 1.08,
        "edge": 0.32,
        "contrast": 1.20,
        "dither": 0.03,
        "dir_edges": False,
        "scan": 0.28,
        "glow": 0.40,
        "noise": 0.025,
        "crt": True,
        "anim": "Matrix Reveal",
    },
    "Warm Amber": {
        "note": "Vintage amber monitor glow on pure black.",
        "bg": "Classic Pure Black",
        "theme": "Retro Amber",
        "palette": "Classic (@#$%&*+=-:. )",
        "polarity": "adaptive_portrait",
        "cols": 144,
        "density": 1.08,
        "edge": 0.32,
        "contrast": 1.20,
        "dither": 0.03,
        "dir_edges": True,
        "scan": 0.28,
        "glow": 0.36,
        "noise": 0.025,
        "crt": True,
        "anim": "Scanning Effect",
    },
}

# Friendly labels -> internal animation engine names
MOTION_LABELS = {
    "Subtle Flicker": "Terminal Animation",
    "Matrix Rain": "Matrix Reveal",
    "Laser Scan": "Scanning Effect",
    "Slow Zoom": "Cinematic Zoom",
    "Eye Focus": "Eye Tracking Effect",
    "Gentle Wave": "Wave Distortion",
    "Digital Glitch": "Glitch Effect",
    "Fade In Reveal": "Random Character Reveal",
}
MOTION_REV = {v: k for k, v in MOTION_LABELS.items()}

# Friendly real-world output sizes -> preset keys in renderer.OUTPUT_PRESETS
SIZE_LABELS = {
    "Square Post (1:1 · 1080×1080)": "1080 × 1080 (Square HD / Feed)",
    "Instagram Reel / TikTok (9:16)": "1080 × 1920 (Vertical HD / Reels)",
    "YouTube / Widescreen (16:9)": "1920 × 1080 (Landscape Full HD)",
    "Match Original Shape (HD)": "Original Aspect (Full HD 1920px)",
    "Square Ultra HD (1440×1440)": "1440 × 1440 (Square QHD Ultra)",
    "4K Reel / Vertical (2160×3840)": "2160 × 3840 (4K Vertical / Reels)",
}

DETAIL_LEVELS = {
    "Bold & Retro": 100,
    "Balanced": 136,
    "Sharp": 164,
    "Ultra Fine": 212,
}

_LOGO_SVG = """
<svg width="34" height="34" viewBox="0 0 34 34" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect x="1" y="1" width="32" height="32" rx="8" fill="#181B22" stroke="rgba(255,255,255,0.18)" stroke-width="1"/>
  <rect x="6.5" y="6.5" width="5.2" height="5.2" rx="1.4" fill="#F1F0EB"/>
  <rect x="14.4" y="6.5" width="5.2" height="5.2" rx="1.4" fill="#9DA3AE"/>
  <rect x="22.3" y="6.5" width="5.2" height="5.2" rx="1.4" fill="#F1F0EB" fill-opacity="0.32"/>
  <rect x="6.5" y="14.4" width="5.2" height="5.2" rx="1.4" fill="#9DA3AE"/>
  <rect x="14.4" y="14.4" width="5.2" height="5.2" rx="1.4" fill="#F1F0EB"/>
  <rect x="22.3" y="14.4" width="5.2" height="5.2" rx="1.4" fill="#F1F0EB"/>
  <rect x="6.5" y="22.3" width="5.2" height="5.2" rx="1.4" fill="#F1F0EB" fill-opacity="0.32"/>
  <rect x="14.4" y="22.3" width="5.2" height="5.2" rx="1.4" fill="#F1F0EB"/>
  <rect x="22.3" y="22.3" width="5.2" height="5.2" rx="1.4" fill="#6F7582"/>
</svg>
""".strip()


def _show_image(img, caption: Optional[str] = None) -> None:
    """Display an image compatibly across Streamlit 1.32 through 1.57+."""
    sig = inspect.signature(st.image).parameters
    if "use_container_width" in sig:
        st.image(img, caption=caption, use_container_width=True)
    else:
        st.image(img, caption=caption, use_column_width=True)


@st.cache_resource(show_spinner=False)
def _check_backends() -> dict:
    backends = {}
    for name in ("cv2", "mediapipe", "scipy"):
        try:
            __import__(name)
            backends[name] = True
        except Exception:
            backends[name] = False
    backends["ffmpeg"] = detect_ffmpeg() is not None
    return backends


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_inspect_media(path: str, file_size: int, mtime_ns: int):
    return inspect_media(path)


def _fast_inspect_media(path: str):
    p = Path(path)
    if not p.exists() or not p.is_file():
        return inspect_media(path)
    stat = p.stat()
    return _cached_inspect_media(str(p), stat.st_size, stat.st_mtime_ns)


@st.cache_data(show_spinner=False, max_entries=24)
def _cached_load_image(path: str, file_size: int, mtime_ns: int) -> np.ndarray:
    return load_image_rgb(path)


def _fast_load_image(path: str) -> np.ndarray:
    p = Path(path)
    stat = p.stat()
    return _cached_load_image(str(p), stat.st_size, stat.st_mtime_ns)


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_render_preview(
    input_path: str,
    file_size: int,
    mtime_ns: int,
    kind: str,
    pos_pct: int,
    total_frames: int,
    ascii_tuple: tuple,
    anim_tuple: tuple,
    fx_tuple: tuple,
    out_w: int,
    out_h: int,
    fps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cache both raw frame and rendered ASCII preview for instant UI response."""
    if kind == "image":
        raw_rgb = load_image_rgb(input_path)
    else:
        raw_rgb = read_video_frame_at(input_path, progress=pos_pct / 100.0)

    ascii_cfg = AsciiConfig(
        cols=ascii_tuple[0],
        density=ascii_tuple[1],
        palette=ascii_tuple[2],
        mode=ascii_tuple[3],
        polarity=ascii_tuple[4],
        edge_boost=ascii_tuple[5],
        contrast=ascii_tuple[6],
        isolate_subject=ascii_tuple[7],
        crop_to_subject=ascii_tuple[8],
        dithering=ascii_tuple[9],
        directional_edges=ascii_tuple[10],
    )
    anim_cfg = AnimationConfig(
        mode=anim_tuple[0],
        secondary_mode=anim_tuple[1],
        intensity=anim_tuple[2],
        show_eye_reticle=anim_tuple[3],
        show_terminal_hud=anim_tuple[4],
    )
    fx_cfg = EffectsConfig(
        theme=fx_tuple[0],
        background_style=fx_tuple[1],
        crt_mode=fx_tuple[2],
        scanlines=fx_tuple[3],
        rgb_glow=fx_tuple[4],
        digital_noise=fx_tuple[5],
        flicker=fx_tuple[6],
        letterbox=fx_tuple[7],
    )
    exp_cfg = ExportSettings(output_width=out_w, output_height=out_h, fps=fps)
    pipe = AsciiMotionPipeline(ascii_cfg, anim_cfg, fx_cfg, exp_cfg)
    # 880px preview is indistinguishable from 1440px in a side-by-side column,
    # ~2.5x faster to render, and ~3x smaller to send over the network.
    rendered = pipe.render_single_preview(
        raw_rgb,
        progress=pos_pct / 100.0,
        total_frames=total_frames,
        preview_max_dim=880,
    )
    return raw_rgb, rendered


def _save_uploaded_to_temp(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix.lower() or ".bin"
    fd, tmp_path = tempfile.mkstemp(prefix="ams_", suffix=suffix)
    os.close(fd)
    with open(tmp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return tmp_path


def _extract_frame_at(path: str, kind: str, progress: float = 0.0) -> np.ndarray:
    if kind == "image":
        return load_image_rgb(path)
    return read_video_frame_at(path, progress=progress)


def _reset_outputs() -> None:
    for key in (
        "output_mp4",
        "last_result_meta",
        "preview_mp4",
        "preview_mp4_meta",
        "preview_mp4_token",
        "output_png_bytes",
        "output_txt_bytes",
    ):
        st.session_state[key] = None


def _render_browser_webcam_recorder(bg_is_white: bool = False, cols: int = 104) -> None:
    """Real-time HTML5 webcam → live ASCII canvas + direct ASCII video recording."""
    bg_hex = "#FFFFFF" if bg_is_white else "#060606"
    fg_hex = "#111317" if bg_is_white else "#EEECE6"
    invert_flag = "true" if bg_is_white else "false"
    cols_clamped = int(max(64, min(148, cols)))

    html = f"""
    <div style="background:#14161c;border:1px solid rgba(255,255,255,0.09);border-radius:14px;padding:16px;color:#edf0f4;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
        <div style="font-size:13.5px;font-weight:600;color:#f3f4f6;">Live ASCII Video Recorder</div>
        <span id="statusBadge" style="font-size:12px;color:#9ca3af;">Camera off</span>
      </div>
      <video id="liveVid" autoplay muted playsinline style="display:none;"></video>
      <canvas id="workCanvas" style="display:none;"></canvas>
      <canvas id="asciiCanvas" width="768" height="432" style="width:100%;max-height:245px;background:{bg_hex};border-radius:10px;border:1px solid rgba(255,255,255,0.12);display:block;object-fit:contain;"></canvas>
      <video id="playVid" controls playsinline style="display:none;width:100%;max-height:245px;background:{bg_hex};border-radius:10px;margin-top:8px;border:1px solid rgba(255,255,255,0.14);"></video>
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:12px;align-items:center;">
        <button id="btnEnable" style="background:#232732;color:#f3f4f6;border:1px solid rgba(255,255,255,0.14);border-radius:8px;padding:7px 13px;cursor:pointer;font-size:12.5px;font-weight:500;">Turn on camera</button>
        <button id="btnRec" disabled style="background:#f1f0eb;color:#111317;border:none;border-radius:8px;padding:7px 13px;cursor:pointer;font-size:12.5px;font-weight:600;">Record ASCII video</button>
        <button id="btnStop" disabled style="background:#dc2626;color:#fff;border:none;border-radius:8px;padding:7px 13px;cursor:pointer;font-size:12.5px;font-weight:600;">Stop</button>
        <a id="btnSave" style="display:none;background:#f1f0eb;color:#111317;text-decoration:none;border-radius:8px;padding:7px 13px;font-size:12.5px;font-weight:600;">Download ASCII video</a>
      </div>
      <div id="helper" style="font-size:12px;color:#939aa6;margin-top:10px;line-height:1.45;">
        Turns your live webcam directly into ASCII and saves the <b>ASCII video recording</b> when you press Stop.
      </div>
    </div>
    <script>
      const BG = "{bg_hex}";
      const FG = "{fg_hex}";
      const INVERT = {invert_flag};
      const COLS = {cols_clamped};
      const RAMP = " .:-=+*#%@";

      const liveVid = document.getElementById('liveVid');
      const work = document.getElementById('workCanvas');
      const wCtx = work.getContext('2d', {{ willReadFrequently: true }});
      const asciiC = document.getElementById('asciiCanvas');
      const aCtx = asciiC.getContext('2d');
      const playVid = document.getElementById('playVid');
      const btnEnable = document.getElementById('btnEnable');
      const btnRec = document.getElementById('btnRec');
      const btnStop = document.getElementById('btnStop');
      const btnSave = document.getElementById('btnSave');
      const badge = document.getElementById('statusBadge');
      const helper = document.getElementById('helper');

      let stream = null, rec = null, chunks = [], timer = null, secs = 0, rafId = null;

      function paintIdle() {{
        aCtx.fillStyle = BG;
        aCtx.fillRect(0, 0, asciiC.width, asciiC.height);
        aCtx.fillStyle = INVERT ? "#555" : "#888";
        aCtx.font = "15px Consolas, monospace";
        aCtx.textAlign = "center";
        aCtx.fillText("ASCII preview will appear here", asciiC.width / 2, asciiC.height / 2);
      }}
      paintIdle();

      function drawAsciiFrame() {{
        if (!liveVid.videoWidth || !liveVid.videoHeight) {{
          rafId = requestAnimationFrame(drawAsciiFrame);
          return;
        }}
        const vw = liveVid.videoWidth, vh = liveVid.videoHeight;
        const charW = asciiC.width / COLS;
        const charH = charW * 1.85;
        const rows = Math.max(16, Math.floor(asciiC.height / charH));

        if (work.width !== COLS || work.height !== rows) {{
          work.width = COLS;
          work.height = rows;
        }}
        // Mirror horizontally like a natural selfie camera
        wCtx.save();
        wCtx.translate(COLS, 0);
        wCtx.scale(-1, 1);
        wCtx.drawImage(liveVid, 0, 0, COLS, rows);
        wCtx.restore();

        const data = wCtx.getImageData(0, 0, COLS, rows).data;
        aCtx.fillStyle = BG;
        aCtx.fillRect(0, 0, asciiC.width, asciiC.height);
        aCtx.fillStyle = FG;
        aCtx.font = Math.max(7, Math.floor(charH * 1.02)) + "px Consolas, monospace";
        aCtx.textBaseline = "top";
        aCtx.textAlign = "left";

        const maxI = RAMP.length - 1;
        for (let r = 0; r < rows; r++) {{
          let line = "";
          const rowOff = r * COLS * 4;
          for (let c = 0; c < COLS; c++) {{
            const i = rowOff + c * 4;
            let lum = (0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]) / 255.0;
            // Subtle contrast boost so faces read crisply
            lum = Math.max(0, Math.min(1, (lum - 0.5) * 1.32 + 0.5));
            const idx = Math.round((INVERT ? (1 - lum) : lum) * maxI);
            line += RAMP[idx];
          }}
          aCtx.fillText(line, 2, r * charH);
        }}
        rafId = requestAnimationFrame(drawAsciiFrame);
      }}

      btnEnable.onclick = async () => {{
        badge.style.color = '#fbbf24';
        badge.textContent = 'Requesting camera…';
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {{
          badge.textContent = 'Blocked here';
          helper.innerHTML = 'Live video is blocked in this embedded window. Use <b>Take a photo</b> on the left or open <b>http://localhost:8501</b> directly in Chrome/Edge.';
          return;
        }}
        try {{
          stream = await navigator.mediaDevices.getUserMedia({{ video: {{ width: {{ ideal: 640 }}, height: {{ ideal: 360 }} }}, audio: true }});
        }} catch (e1) {{
          try {{
            stream = await navigator.mediaDevices.getUserMedia({{ video: true, audio: false }});
          }} catch (e2) {{
            badge.style.color = '#f87171';
            badge.textContent = 'Camera unavailable';
            helper.innerHTML = 'Camera access blocked or missing. Open <b>http://localhost:8501</b> in Chrome/Edge and allow camera permission.';
            return;
          }}
        }}
        liveVid.srcObject = stream;
        try {{ await liveVid.play(); }} catch (_) {{}}
        if (!rafId) rafId = requestAnimationFrame(drawAsciiFrame);
        btnRec.disabled = false;
        badge.style.color = '#4ade80';
        badge.textContent = 'Live ASCII';
        helper.innerHTML = 'Live! Click <b>Record ASCII video</b> to record directly in ASCII format.';
      }};

      btnRec.onclick = () => {{
        if (!stream) return;
        chunks = []; secs = 0;
        const asciiStream = asciiC.captureStream(24);
        // Attach microphone audio if available
        stream.getAudioTracks().forEach(t => asciiStream.addTrack(t));
        const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp9') ? 'video/webm;codecs=vp9'
                   : MediaRecorder.isTypeSupported('video/webm') ? 'video/webm' : '';
        rec = mime ? new MediaRecorder(asciiStream, {{ mimeType: mime }}) : new MediaRecorder(asciiStream);
        rec.ondataavailable = e => {{ if (e.data && e.data.size > 0) chunks.push(e.data); }};
        rec.onstop = () => {{
          const blob = new Blob(chunks, {{ type: rec.mimeType || 'video/webm' }});
          const url = URL.createObjectURL(blob);
          playVid.src = url;
          playVid.style.display = 'block';
          btnSave.href = url;
          btnSave.download = 'ascii_recording.webm';
          btnSave.style.display = 'inline-block';
          badge.style.color = '#f1f0eb';
          badge.textContent = 'ASCII ready (' + secs + 's)';
          helper.innerHTML = 'Done! Play your <b>ASCII video</b> below or click <b>Download ASCII video</b>.';
          clearInterval(timer);
        }};
        rec.start();
        btnRec.disabled = true;
        btnStop.disabled = false;
        btnSave.style.display = 'none';
        playVid.style.display = 'none';
        badge.style.color = '#f87171';
        badge.textContent = 'Recording ASCII 0s';
        timer = setInterval(() => {{ secs++; badge.textContent = 'Recording ASCII ' + secs + 's'; }}, 1000);
      }};

      btnStop.onclick = () => {{
        if (rec && rec.state !== 'inactive') rec.stop();
        btnStop.disabled = true;
        btnRec.disabled = false;
      }};
    </script>
    """
    components.html(html, height=540, scrolling=False)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        [data-testid="stSidebar"] {
            background: #101217;
            border-right: 1px solid rgba(255,255,255,0.06);
        }
        /* Clean, calm header */
        .ams-top {
            display: flex;
            align-items: center;
            gap: 0.85rem;
            margin-bottom: 1.15rem;
        }
        .ams-name {
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #f5f5f3;
            line-height: 1.15;
        }
        .ams-desc {
            font-size: 0.94rem;
            color: #9ba1ad;
            margin-top: 0.14rem;
        }
        /* Subtle section titles */
        .ams-section {
            font-size: 0.95rem;
            font-weight: 600;
            color: #ecebe7;
            margin: 0.65rem 0 0.45rem 0;
        }
        .ams-meta {
            font-size: 0.83rem;
            color: #959ba7;
            margin: 0.35rem 0 0.85rem 0;
        }
        .ams-card {
            background: #13151b;
            border: 1px solid rgba(255,255,255,0.07);
            border-radius: 12px;
            padding: 1rem 1.1rem;
            height: 100%;
        }
        .ams-card-title {
            font-size: 0.93rem;
            font-weight: 600;
            color: #f2f1ed;
            margin-bottom: 0.25rem;
        }
        .ams-card-text {
            font-size: 0.84rem;
            color: #989fab;
            line-height: 1.5;
        }
        /* Soft refined buttons & media frames */
        div.stButton > button[kind="primary"] {
            background: #efeee9;
            color: #101216;
            border: none;
            font-weight: 600;
            border-radius: 9px;
            padding-top: 0.52rem;
            padding-bottom: 0.52rem;
        }
        div.stButton > button[kind="primary"]:hover {
            background: #ffffff;
            color: #090a0d;
        }
        div.stButton > button {
            border-radius: 9px;
            border: 1px solid rgba(255,255,255,0.13);
            font-weight: 500;
        }
        div[data-testid="stFileUploader"] section {
            background: #13151b;
            border: 1px dashed rgba(255,255,255,0.18);
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }
        div[data-testid="stImage"] img {
            border-radius: 10px;
            border: 1px solid rgba(255,255,255,0.08);
        }
        .ams-footer {
            margin-top: 2.2rem;
            padding-top: 0.95rem;
            border-top: 1px solid rgba(255,255,255,0.07);
            font-size: 0.80rem;
            color: #7b8290;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="AsciiVerse",
        page_icon="▣",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    backends = _check_backends()

    # Clean, human header
    st.markdown(
        f"""
        <div class="ams-top">
            {_LOGO_SVG}
            <div>
                <div class="ams-name">AsciiVerse</div>
                <div class="ams-desc">Turn any photo, video, or webcam clip into crisp animated ASCII art.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "input_path" not in st.session_state:
        st.session_state["input_path"] = str(SAMPLE_IMAGE_PATH) if SAMPLE_IMAGE_PATH.exists() else None
    if "input_token" not in st.session_state:
        st.session_state["input_token"] = "sample_photo" if SAMPLE_IMAGE_PATH.exists() else None

    cur_p = st.session_state.get("input_path")
    if cur_p and not os.path.isfile(cur_p):
        st.session_state["input_path"] = str(SAMPLE_IMAGE_PATH) if SAMPLE_IMAGE_PATH.exists() else None
        st.session_state["input_token"] = "sample_photo" if SAMPLE_IMAGE_PATH.exists() else None
        _reset_outputs()

    # =========================
    # Simple, Natural Sidebar
    # =========================
    with st.sidebar:
        st.markdown("### Customize")

        look_name = st.selectbox("Look", list(LOOKS.keys()), index=0)
        look = LOOKS[look_name]
        st.caption(look["note"])

        bg_bw_choice = st.radio(
            "Background color",
            ["Black", "White"],
            index=1 if look_name == "Black Ink on Paper" else 0,
            horizontal=True,
            help="Instantly switch between a Black background (bright letters) and a White background (dark black letters).",
        )
        default_bg_key = "Pure White (#FFFFFF)" if bg_bw_choice == "White" else look["bg"]
        default_theme_key = "Charcoal Ink (Black on Light)" if bg_bw_choice == "White" else look["theme"]
        default_pol_key = "dark_ink" if bg_bw_choice == "White" else look["polarity"]
        if bg_bw_choice == "White" and default_bg_key == "Classic Pure Black":
            default_bg_key = "Pure White (#FFFFFF)"

        proc_mode_label = st.radio(
            "What's in your shot?",
            ["Face / Portrait", "Full Body"],
            horizontal=True,
        )
        proc_mode = "face" if proc_mode_label == "Face / Portrait" else "body"
        isolate_subject = st.toggle("Remove background", value=True)

        detail_label = st.select_slider(
            "Detail level",
            options=list(DETAIL_LEVELS.keys()),
            value="Sharp",
            help="Higher detail preserves finer facial features; Bold & Retro uses larger characters.",
        )
        cols = DETAIL_LEVELS[detail_label]

        default_motion_label = MOTION_REV.get(look["anim"], "Subtle Flicker")
        motion_labels_list = list(MOTION_LABELS.keys())
        motion_label = st.selectbox(
            "Video motion",
            motion_labels_list,
            index=motion_labels_list.index(default_motion_label),
        )
        anim_mode = MOTION_LABELS[motion_label]

        size_label = st.selectbox("Output size", list(SIZE_LABELS.keys()), index=0)
        preset_size = OUTPUT_PRESETS[SIZE_LABELS[size_label]]

        # Keep power-user controls neatly tucked away so everyday users stay relaxed
        with st.expander("Advanced settings", expanded=False):
            custom_cols = st.slider("Exact character columns", 48, 320, cols, 4)
            cols = custom_cols
            density = st.slider("Character fill", 0.45, 1.70, float(look["density"]), 0.05)

            palette_names = list(PALETTES.keys()) + ["Custom characters"]
            pal_idx = palette_names.index(look["palette"]) if look["palette"] in palette_names else 0
            palette_choice = st.selectbox("Character set", palette_names, index=pal_idx)
            if palette_choice == "Custom characters":
                palette_str = st.text_input("Characters (darkest → lightest)", value="@%#*+=-:. ")
            else:
                palette_str = PALETTES[palette_choice]

            polarity_options = [
                "Bright subject on dark",
                "Balanced portrait",
                "Dark ink on light",
            ]
            pol_map = {
                "Bright subject on dark": "bright_on_dark",
                "Balanced portrait": "adaptive_portrait",
                "Dark ink on light": "dark_ink",
            }
            pol_rev = {v: k for k, v in pol_map.items()}
            polarity_label = st.selectbox(
                "Light & shadow style",
                polarity_options,
                index=polarity_options.index(pol_rev[default_pol_key]),
            )
            polarity = pol_map[polarity_label]

            crop_to_subject = st.toggle("Auto-crop around person", value=False)
            directional_edges = st.toggle("Clean outline strokes (/ \\ | -)", value=bool(look["dir_edges"]))
            dithering = st.slider("Smooth shading", 0.0, 0.12, float(look["dither"]), 0.005)
            edge_boost = st.slider("Edge sharpness", 0.0, 0.9, float(look["edge"]), 0.04)
            contrast = st.slider("Contrast", 0.7, 1.8, float(look["contrast"]), 0.04)

            st.markdown("---")
            bg_keys = list(BACKGROUND_STYLES.keys())
            bg_style = st.selectbox(
                "Background",
                bg_keys,
                index=bg_keys.index(default_bg_key) if default_bg_key in bg_keys else 0,
            )
            theme_keys = list(COLOR_THEMES.keys())
            theme = st.selectbox(
                "Letter color",
                theme_keys,
                index=theme_keys.index(default_theme_key) if default_theme_key in theme_keys else 0,
            )
            crt_mode = st.toggle("Screen scanlines & vignette", value=bool(look["crt"]) and bg_bw_choice != "White")
            scanlines = st.slider("Scanlines", 0.0, 1.0, float(look["scan"]), 0.04) if crt_mode else 0.0
            rgb_glow = st.slider("Soft glow", 0.0, 1.0, 0.0 if bg_bw_choice == "White" else float(look["glow"]), 0.04)
            digital_noise = st.slider("Subtle grain", 0.0, 0.35, float(look["noise"]), 0.01)
            flicker = st.slider("Flicker", 0.0, 0.30, 0.02, 0.01)
            letterbox = st.toggle("Cinematic black bars", value=False)

            st.markdown("---")
            anim_intensity = st.slider("Motion strength", 0.15, 1.0, 0.55, 0.05)
            secondary_label = st.selectbox(
                "Blend into a 2nd motion (optional)",
                ["None"] + [m for m in motion_labels_list if m != motion_label],
                index=0,
            )
            secondary_mode = None if secondary_label == "None" else MOTION_LABELS[secondary_label]
            show_eye_reticle = st.toggle("Show eye brackets", value=(anim_mode == "Eye Tracking Effect"))
            show_hud = st.toggle("Show timecode overlay", value=False)

            st.markdown("---")
            fps = st.select_slider("Frame rate (FPS)", options=[24, 30, 60], value=24)
            quality_label = st.selectbox(
                "Video sharpness",
                ["Best quality", "Balanced", "Smaller file"],
                index=0,
            )
            crf_val = {"Best quality": 15, "Balanced": 18, "Smaller file": 22}[quality_label]
            speed_label = st.selectbox("Render speed", ["Fast", "Balanced", "Smallest file"], index=0)
            enc_preset = {"Fast": "veryfast", "Balanced": "fast", "Smallest file": "medium"}[speed_label]
            image_duration = st.slider("Photo animation length (sec)", 2.0, 15.0, 4.0, 0.5)
            preserve_audio = st.toggle("Keep original audio", value=True)

    # =========================
    # Clean Main Navigation
    # =========================
    tab_create, tab_webcam, tab_examples = st.tabs(["Create", "Webcam", "Examples"])

    with tab_create:
        up_col, quick_col = st.columns([2.2, 1.0])
        with up_col:
            uploaded = st.file_uploader(
                "Upload a photo or video",
                type=["jpg", "jpeg", "png", "webp", "mp4", "mov", "avi", "mkv", "webm"],
                label_visibility="collapsed",
                help="Supports JPG, PNG, WEBP photos and MP4, MOV, AVI, MKV, WEBM videos.",
            )
            if uploaded is not None:
                token = f"upload:{uploaded.name}:{uploaded.size}"
                if st.session_state["input_token"] != token:
                    try:
                        tmp_path = _save_uploaded_to_temp(uploaded)
                        inspect_media(tmp_path)
                        st.session_state["input_path"] = tmp_path
                        st.session_state["input_token"] = token
                        _reset_outputs()
                    except MediaValidationError as exc:
                        st.error(f"Could not open that file: {exc}")

        with quick_col:
            st.caption("Or try a sample:")
            qc1, qc2 = st.columns(2)
            with qc1:
                if SAMPLE_IMAGE_PATH.exists() and st.button("Sample photo", use_container_width=True):
                    st.session_state["input_path"] = str(SAMPLE_IMAGE_PATH)
                    st.session_state["input_token"] = "sample_photo"
                    _reset_outputs()
                    st.rerun()
            with qc2:
                if DEMO_VIDEO_IN.exists() and st.button("Sample video", use_container_width=True):
                    st.session_state["input_path"] = str(DEMO_VIDEO_IN)
                    st.session_state["input_token"] = "demo_video"
                    _reset_outputs()
                    st.rerun()

        active_path = st.session_state.get("input_path")
        if not active_path:
            st.info("Upload a photo or video, or click a sample button to begin.")
        else:
            try:
                media_info = _fast_inspect_media(active_path)
            except MediaValidationError as exc:
                st.error(f"Could not read media: {exc}")
                media_info = None

            if media_info is not None:
                out_w, out_h = resolve_output_size(preset_size, media_info.width, media_info.height, max_edge=1920)

                ascii_cfg = AsciiConfig(
                    cols=cols,
                    density=density,
                    palette=palette_str,
                    mode=proc_mode,
                    polarity=polarity,
                    edge_boost=edge_boost,
                    contrast=contrast,
                    isolate_subject=isolate_subject,
                    crop_to_subject=crop_to_subject,
                    dithering=dithering,
                    directional_edges=directional_edges,
                )
                anim_cfg = AnimationConfig(
                    mode=anim_mode,
                    secondary_mode=secondary_mode,
                    intensity=anim_intensity,
                    show_eye_reticle=show_eye_reticle,
                    show_terminal_hud=show_hud,
                )
                fx_cfg = EffectsConfig(
                    theme=theme,
                    background_style=bg_style,
                    crt_mode=crt_mode,
                    scanlines=scanlines,
                    rgb_glow=rgb_glow,
                    digital_noise=digital_noise,
                    flicker=flicker,
                    letterbox=letterbox,
                )
                export_cfg = ExportSettings(
                    output_width=out_w,
                    output_height=out_h,
                    fps=fps,
                    preserve_audio=preserve_audio,
                    image_duration_sec=image_duration,
                    crf=crf_val,
                    preset=enc_preset,
                )
                pipeline = AsciiMotionPipeline(ascii_cfg, anim_cfg, fx_cfg, export_cfg)

                # Compact plain-English summary line
                dur_txt = f" · {media_info.duration_sec:.1f}s" if media_info.kind == "video" else f" · {image_duration:.0f}s clip"
                aud_txt = " · audio kept" if (media_info.kind == "video" and media_info.has_audio and preserve_audio) else ""
                st.markdown(
                    f'<div class="ams-meta"><b>{media_info.kind.capitalize()}</b> · {media_info.width}×{media_info.height}{dur_txt} &nbsp;→&nbsp; Output <b>{out_w}×{out_h}</b>{aud_txt}</div>',
                    unsafe_allow_html=True,
                )

                # Side-by-side playable preview for videos
                if media_info.kind == "video":
                    auto_trigger = (
                        st.session_state.get("preview_mp4_token") != st.session_state.get("input_token")
                        and media_info.duration_sec <= 15.0
                        and backends["ffmpeg"]
                    )
                    vp_head1, vp_head2 = st.columns([2.2, 1.0])
                    with vp_head1:
                        st.markdown('<div class="ams-section">Video Preview</div>', unsafe_allow_html=True)
                    with vp_head2:
                        regen_btn = st.button("Refresh preview", use_container_width=True)

                    if regen_btn or auto_trigger:
                        p_bar = st.progress(0.0, text=f"Creating {media_info.duration_sec:.1f}s ASCII preview...")
                        prev_out = str(OUTPUT_DIR / "_live_preview.mp4")

                        def _on_prev(done: int, total: int, _msg: str, _thumb: Optional[np.ndarray]) -> None:
                            frac = min(1.0, max(0.0, float(done) / max(1.0, float(total))))
                            p_bar.progress(frac, text=f"Creating preview… {int(frac * 100)}%")

                        try:
                            prev_res = pipeline.render_video_preview(
                                media_info,
                                prev_out,
                                preview_max_dim=720,
                                progress_callback=_on_prev,
                            )
                            p_bar.empty()
                            st.session_state["preview_mp4"] = prev_res.output_path
                            st.session_state["preview_mp4_meta"] = prev_res
                            st.session_state["preview_mp4_token"] = st.session_state.get("input_token")
                        except Exception as exc:
                            p_bar.empty()
                            st.error(f"Could not create preview: {exc}")

                    vc1, vc2 = st.columns(2)
                    with vc1:
                        st.caption("Before")
                        st.video(active_path)
                    with vc2:
                        prev_path = st.session_state.get("preview_mp4")
                        prev_meta = st.session_state.get("preview_mp4_meta")
                        if prev_path and os.path.isfile(prev_path):
                            st.caption(f"After · {prev_meta.duration_sec:.1f}s ASCII preview")
                            st.video(prev_path)
                        else:
                            st.info("Click **Refresh preview** to watch your full video in ASCII.")

                # Before / After frame comparison (default visible for photos; neatly expandable for videos)
                est_total = max(
                    24,
                    int(round((image_duration if media_info.kind == "image" else max(1.0, media_info.duration_sec)) * fps)),
                )
                src_preview_rgb: Optional[np.ndarray] = None
                preview_pos = 72 if media_info.kind == "image" else 50

                def _draw_pair(pos_pct: int) -> Optional[np.ndarray]:
                    # Instant zero-CPU fast path for default sample photo & default look!
                    is_fast_sample = (
                        media_info.kind == "image"
                        and active_path == str(SAMPLE_IMAGE_PATH)
                        and DEMO_PHOTO_OUT.exists()
                        and look_name == "Silver Film (Default)"
                        and bg_bw_choice == "Black"
                        and proc_mode == "face"
                        and isolate_subject
                        and detail_label == "Sharp"
                        and anim_mode == "Terminal Animation"
                        and pos_pct == 72
                    )
                    try:
                        if is_fast_sample:
                            raw_rgb = _fast_load_image(active_path)
                            rendered = _fast_load_image(str(DEMO_PHOTO_OUT))
                        else:
                            p_stat = Path(active_path).stat()
                            raw_rgb, rendered = _cached_render_preview(
                                active_path,
                                p_stat.st_size,
                                p_stat.st_mtime_ns,
                                media_info.kind,
                                int(pos_pct),
                                int(est_total),
                                (
                                    cols,
                                    density,
                                    palette_str,
                                    proc_mode,
                                    polarity,
                                    edge_boost,
                                    contrast,
                                    isolate_subject,
                                    crop_to_subject,
                                    dithering,
                                    directional_edges,
                                ),
                                (
                                    anim_mode,
                                    secondary_mode,
                                    anim_intensity,
                                    show_eye_reticle,
                                    show_hud,
                                ),
                                (
                                    theme,
                                    bg_style,
                                    crt_mode,
                                    scanlines,
                                    rgb_glow,
                                    digital_noise,
                                    flicker,
                                    letterbox,
                                ),
                                out_w,
                                out_h,
                                fps,
                            )
                    except MediaValidationError as exc:
                        st.error(f"Could not read frame: {exc}")
                        return None
                    c1, c2 = st.columns(2)
                    with c1:
                        _show_image(raw_rgb, caption="Before")
                    with c2:
                        _show_image(rendered, caption=f"After · {look_name}")
                    return raw_rgb

                if media_info.kind == "image":
                    preview_pos = int(st.session_state.get("img_anim_pos", 72))
                    src_preview_rgb = _draw_pair(preview_pos)
                    preview_pos = st.slider(
                        "Preview moment in animation",
                        0,
                        100,
                        value=preview_pos,
                        step=1,
                        key="img_anim_pos",
                        help="Slide to see how the animation looks from start to finish.",
                    )
                else:
                    with st.expander("Inspect a specific frame", expanded=False):
                        preview_pos = st.slider("Position in video (%)", 0, 100, 50, 1)
                        src_preview_rgb = _draw_pair(preview_pos)
                    if src_preview_rgb is None:
                        try:
                            src_preview_rgb = _extract_frame_at(active_path, media_info.kind, progress=preview_pos / 100.0)
                        except MediaValidationError:
                            src_preview_rgb = None

                # Clean Export Row
                st.markdown("---")
                ex1, ex2, ex3 = st.columns([1.35, 1.0, 1.0])
                with ex1:
                    start_btn = st.button("Download Video (MP4)", type="primary", use_container_width=True)
                with ex2:
                    gen_png_btn = st.button("Save Image (PNG)", use_container_width=True)
                with ex3:
                    gen_txt_btn = st.button("Save Text (.txt)", use_container_width=True)

                if not backends["ffmpeg"]:
                    st.warning("Video export requires FFmpeg — install `imageio-ffmpeg` to enable MP4 downloads.")

                if gen_png_btn and src_preview_rgb is not None:
                    with st.spinner(f"Preparing {out_w}×{out_h} image…"):
                        hi_img = pipeline.render_high_res_image(
                            src_preview_rgb,
                            progress=preview_pos / 100.0,
                            total_frames=est_total,
                        )
                        buf = BytesIO()
                        Image.fromarray(hi_img).save(buf, format="PNG", compress_level=3)
                        st.session_state["output_png_bytes"] = buf.getvalue()
                        st.session_state["output_png_name"] = f"asciiverse_{out_w}x{out_h}.png"
                        st.session_state["output_png_dim"] = f"{out_w}×{out_h}"
                        st.success("Your image is ready below.")

                if gen_txt_btn:
                    with st.spinner("Creating plain-text ASCII…"):
                        txt_content = pipeline.export_ascii_text_video(
                            media_info,
                            max_frames=min(120, max(1, int(round(max(1.0, media_info.duration_sec) * 12))))
                            if media_info.kind == "video"
                            else 1,
                            target_fps=12,
                        )
                        st.session_state["output_txt_bytes"] = txt_content.encode("utf-8")
                        st.session_state["output_txt_name"] = f"asciiverse_{cols}cols.txt"
                        st.success("Your text file is ready below.")

                if st.session_state.get("output_png_bytes") or st.session_state.get("output_txt_bytes"):
                    dc1, dc2 = st.columns(2)
                    if st.session_state.get("output_png_bytes"):
                        mb = len(st.session_state["output_png_bytes"]) / (1024.0 * 1024.0)
                        with dc1:
                            st.download_button(
                                f"Click to save PNG ({st.session_state['output_png_dim']} · {mb:.1f} MB)",
                                data=st.session_state["output_png_bytes"],
                                file_name=st.session_state["output_png_name"],
                                mime="image/png",
                                use_container_width=True,
                            )
                    if st.session_state.get("output_txt_bytes"):
                        kb = len(st.session_state["output_txt_bytes"]) / 1024.0
                        with dc2:
                            st.download_button(
                                f"Click to save Text (.txt · {kb:.0f} KB)",
                                data=st.session_state["output_txt_bytes"],
                                file_name=st.session_state["output_txt_name"],
                                mime="text/plain",
                                use_container_width=True,
                            )

                if start_btn:
                    safe_mode = anim_mode.lower().replace(" ", "_")
                    out_path = str(OUTPUT_DIR / f"asciiverse_{safe_mode}_{out_w}x{out_h}.mp4")
                    bar = st.progress(0.0, text="Creating your video…")
                    try:
                        def _on_prog(done: int, total: int, _msg: str, _thumb: Optional[np.ndarray]) -> None:
                            frac = min(1.0, max(0.0, float(done) / max(1.0, float(total))))
                            bar.progress(frac, text=f"Creating your video… {int(frac * 100)}%")

                        result = pipeline.render_to_mp4(media_info, out_path, progress_callback=_on_prog)
                        bar.empty()
                        st.session_state["output_mp4"] = result.output_path
                        st.session_state["last_result_meta"] = result
                        if result.warning:
                            st.warning(result.warning)
                        st.success("Your video is ready to watch and download!")
                    except MediaValidationError as exc:
                        bar.empty()
                        st.error(f"Export failed: {exc}")
                    except Exception as exc:
                        bar.empty()
                        st.error(f"Something went wrong while exporting: {exc}")

                out_mp4 = st.session_state.get("output_mp4")
                if out_mp4 and os.path.isfile(out_mp4):
                    st.markdown('<div class="ams-section">Ready to download</div>', unsafe_allow_html=True)
                    rc1, rc2 = st.columns([1.25, 0.75])
                    with rc1:
                        st.video(out_mp4)
                    with rc2:
                        file_bytes = Path(out_mp4).read_bytes()
                        size_mb = len(file_bytes) / (1024.0 * 1024.0)
                        st.download_button(
                            f"Save MP4 file ({size_mb:.1f} MB)",
                            data=file_bytes,
                            file_name=Path(out_mp4).name,
                            mime="video/mp4",
                            type="primary",
                            use_container_width=True,
                        )
                        meta = st.session_state.get("last_result_meta")
                        if meta is not None:
                            audio_str = "Included" if meta.audio_preserved else "None"
                            st.caption(
                                f"{meta.width}×{meta.height} · {meta.fps} FPS · {meta.duration_sec:.1f}s · Audio: {audio_str}"
                            )

    with tab_webcam:
        st.info(
            "**Camera tip:** If your camera does not turn on inside this embedded preview window, "
            "open **http://localhost:8501** directly in **Chrome or Edge**, or record a clip in your "
            "**Windows Camera** app and upload it in **Create**."
        )
        wc1, wc2 = st.columns([1.05, 1.15])
        with wc1:
            st.markdown('<div class="ams-section">Take a photo (recommended)</div>', unsafe_allow_html=True)
            cam_snap = st.camera_input("Snapshot", label_visibility="collapsed")
            if cam_snap is not None:
                token = f"cam:{cam_snap.size}:{hash(cam_snap.getvalue())}"
                if st.session_state["input_token"] != token:
                    tmp_path = _save_uploaded_to_temp(cam_snap)
                    st.session_state["input_path"] = tmp_path
                    st.session_state["input_token"] = token
                    _reset_outputs()
                # Immediately render and show the ASCII result right here in Webcam tab!
                try:
                    snap_rgb = load_image_rgb(st.session_state["input_path"])
                    cam_pipe = AsciiMotionPipeline(
                        AsciiConfig(
                            cols=cols,
                            density=density,
                            palette=palette_str,
                            mode=proc_mode,
                            polarity=polarity,
                            edge_boost=edge_boost,
                            contrast=contrast,
                            isolate_subject=isolate_subject,
                            crop_to_subject=crop_to_subject,
                            dithering=dithering,
                            directional_edges=directional_edges,
                        ),
                        AnimationConfig(mode=anim_mode, intensity=0.45, show_terminal_hud=False),
                        EffectsConfig(
                            theme=theme,
                            background_style=bg_style,
                            crt_mode=crt_mode,
                            scanlines=scanlines,
                            rgb_glow=rgb_glow,
                            digital_noise=digital_noise,
                        ),
                        ExportSettings(output_width=1080, output_height=1080, fps=24),
                    )
                    snap_ascii = cam_pipe.render_single_preview(snap_rgb, progress=0.75, total_frames=48, preview_max_dim=1080)
                    _show_image(snap_ascii, caption=f"Your ASCII photo ({bg_bw_choice} background)")
                    buf_c = BytesIO()
                    Image.fromarray(snap_ascii).save(buf_c, format="PNG")
                    st.download_button(
                        "Download ASCII photo (PNG)",
                        data=buf_c.getvalue(),
                        file_name="webcam_ascii.png",
                        mime="image/png",
                        type="primary",
                        use_container_width=True,
                    )
                except Exception as exc:
                    st.error(f"Could not convert snapshot: {exc}")

            with st.expander("Desktop camera recorder (OpenCV)", expanded=False):
                rec_sec = st.slider("Length (sec)", 2.0, 10.0, 4.0, 0.5)
                oc1, oc2 = st.columns(2)
                with oc1:
                    probe_btn = st.button("Test camera", disabled=not backends["cv2"], use_container_width=True)
                with oc2:
                    rec_btn = st.button("Record ASCII clip", disabled=not backends["cv2"], use_container_width=True)
                if probe_btn:
                    cam_found = detect_available_camera()
                    if cam_found:
                        st.success(f"Camera {cam_found[0]} is ready ({cam_found[1]}).")
                    else:
                        st.warning(
                            "No desktop camera detected. Check Windows Settings → Privacy & security → Camera, "
                            "or close other apps/tabs using the webcam."
                        )
                if rec_btn:
                    rec_bar = st.progress(0.0, text="Recording camera…")
                    fd, rec_path = tempfile.mkstemp(prefix="ams_cam_", suffix=".mp4")
                    os.close(fd)
                    try:
                        record_webcam_clip(
                            rec_path,
                            duration_sec=rec_sec,
                            fps=min(24, fps),
                            progress_callback=lambda p: rec_bar.progress(p * 0.5, text=f"Recording… {int(p * 100)}%"),
                        )
                        st.session_state["input_path"] = rec_path
                        st.session_state["input_token"] = f"rec:{rec_path}"
                        _reset_outputs()
                        # Immediately convert recorded clip to ASCII MP4 right here!
                        rec_info = inspect_media(rec_path)
                        ascii_out_path = str(OUTPUT_DIR / "webcam_ascii_recording.mp4")
                        ow_c, oh_c = resolve_output_size(preset_size, rec_info.width, rec_info.height, max_edge=1080)
                        vid_pipe = AsciiMotionPipeline(
                            AsciiConfig(
                                cols=cols,
                                density=density,
                                palette=palette_str,
                                mode=proc_mode,
                                polarity=polarity,
                                edge_boost=edge_boost,
                                contrast=contrast,
                                isolate_subject=isolate_subject,
                                dithering=dithering,
                                directional_edges=directional_edges,
                            ),
                            AnimationConfig(mode=anim_mode, intensity=0.5, show_terminal_hud=False),
                            EffectsConfig(
                                theme=theme,
                                background_style=bg_style,
                                crt_mode=crt_mode,
                                scanlines=scanlines,
                                rgb_glow=rgb_glow,
                                digital_noise=digital_noise,
                            ),
                            ExportSettings(output_width=ow_c, output_height=oh_c, fps=24, preserve_audio=False, crf=18, preset="veryfast"),
                        )
                        res_cam = vid_pipe.render_to_mp4(
                            rec_info,
                            ascii_out_path,
                            progress_callback=lambda d, t, _m, _th: rec_bar.progress(
                                0.5 + 0.5 * min(1.0, d / max(1, t)),
                                text=f"Converting to ASCII… {int(min(1.0, d / max(1, t)) * 100)}%",
                            ),
                        )
                        rec_bar.empty()
                        st.session_state["output_mp4"] = res_cam.output_path
                        st.session_state["cam_output_mp4"] = res_cam.output_path
                        st.session_state["last_result_meta"] = res_cam
                        st.success("Your ASCII video recording is ready!")
                    except MediaValidationError as exc:
                        rec_bar.empty()
                        st.error(str(exc))

                cam_mp4 = st.session_state.get("cam_output_mp4")
                if cam_mp4 and os.path.isfile(cam_mp4):
                    st.video(cam_mp4)
                    st.download_button(
                        "Download ASCII video (MP4)",
                        data=Path(cam_mp4).read_bytes(),
                        file_name="webcam_ascii_recording.mp4",
                        mime="video/mp4",
                        type="primary",
                        use_container_width=True,
                    )

        with wc2:
            _render_browser_webcam_recorder(bg_is_white=(bg_bw_choice == "White"), cols=min(120, cols))

    with tab_examples:
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown(
                """
                <div class="ams-card">
                    <div class="ams-card-title">1. Add a photo or video</div>
                    <div class="ams-card-text">Upload from your device or record directly from your browser camera. Audio is kept automatically for videos.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(
                """
                <div class="ams-card">
                    <div class="ams-card-title">2. Choose your look</div>
                    <div class="ams-card-text">Pick Silver Film, Grey Studio, Black Ink on Paper, Matrix Green, or Warm Amber — no technical setup required.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g3:
            st.markdown(
                """
                <div class="ams-card">
                    <div class="ams-card-title">3. Save & share</div>
                    <div class="ams-card-text">Export crisp MP4 videos for Reels or YouTube, high-resolution PNG images, or copy-pasteable ASCII text files.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown('<div class="ams-section" style="margin-top:1.25rem;">Try these examples</div>', unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        with d1:
            if SAMPLE_IMAGE_PATH.exists():
                sp1, sp2 = st.columns(2)
                with sp1:
                    _show_image(_fast_load_image(str(SAMPLE_IMAGE_PATH)), caption="Original photo")
                with sp2:
                    if DEMO_PHOTO_OUT.exists():
                        _show_image(_fast_load_image(str(DEMO_PHOTO_OUT)), caption="ASCII result")
                if st.button("Open photo example", use_container_width=True):
                    st.session_state["input_path"] = str(SAMPLE_IMAGE_PATH)
                    st.session_state["input_token"] = "sample_photo"
                    _reset_outputs()
                    st.rerun()

        with d2:
            if DEMO_VIDEO_IN.exists() and DEMO_VIDEO_OUT.exists():
                sv1, sv2 = st.columns(2)
                with sv1:
                    st.video(str(DEMO_VIDEO_IN))
                    st.caption("Original video")
                with sv2:
                    st.video(str(DEMO_VIDEO_OUT))
                    st.caption("ASCII video")
                b1, b2 = st.columns(2)
                with b1:
                    if st.button("Open video example", use_container_width=True):
                        st.session_state["input_path"] = str(DEMO_VIDEO_IN)
                        st.session_state["input_token"] = "demo_video"
                        _reset_outputs()
                        st.rerun()
                with b2:
                    if DEMO_VIDEO_TXT.exists():
                        st.download_button(
                            "Download sample .txt",
                            data=DEMO_VIDEO_TXT.read_bytes(),
                            file_name="sample_ascii.txt",
                            mime="text/plain",
                            use_container_width=True,
                        )

    st.markdown(
        """
        <div class="ams-footer">
            <span>AsciiVerse</span>
            <span>Supports JPG, PNG, WEBP, MP4, MOV, AVI, MKV, WEBM · Private in-session processing</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
