"""Frame-by-frame streaming video processor, webcam recorder, and FFmpeg H.264 exporter.

Never loads entire videos into RAM: frames are decoded sequentially, converted
to ASCII, animated, rendered to the target resolution, post-processed, and piped
straight to FFmpeg's stdin for memory-safe high-quality H.264 MP4 encoding.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from animation_engine import AnimationConfig, AnimationEngine
from ascii_engine import AsciiConfig, AsciiConverter, AsciiFrameData
from body_detector import BodyDetector
from effects import EffectsConfig, VisualEffectsProcessor
from face_detector import FaceDetector
from renderer import AsciiRenderer

try:
    import cv2  # type: ignore

    _HAS_CV2 = True
except Exception:
    cv2 = None
    _HAS_CV2 = False

try:
    import imageio_ffmpeg  # type: ignore

    _HAS_IMAGEIO_FFMPEG = True
except Exception:
    imageio_ffmpeg = None
    _HAS_IMAGEIO_FFMPEG = False


SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


class MediaValidationError(ValueError):
    """Raised when an input image/video is unsupported, empty, or corrupted."""


@dataclass
class MediaInfo:
    """Metadata describing an input image or video file."""

    kind: str  # "image" or "video"
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    has_audio: bool


@dataclass
class ExportSettings:
    """Output video encoding configuration."""

    output_width: int = 1080
    output_height: int = 1920
    fps: int = 30
    preserve_audio: bool = True
    image_duration_sec: float = 5.0
    crf: int = 15  # High-clarity visually lossless H.264 for sharp ASCII edges
    preset: str = "medium"


@dataclass
class RenderResult:
    """Summary returned after exporting an ASCII animation MP4."""

    output_path: str
    encoder: str
    frames_written: int
    fps: int
    width: int
    height: int
    duration_sec: float
    audio_preserved: bool
    render_time_sec: float = 0.0
    warning: Optional[str] = None


ProgressCallback = Callable[[int, int, str, Optional[np.ndarray]], None]


def detect_ffmpeg() -> Optional[str]:
    """Return path to an available FFmpeg executable, or None if unavailable."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    if _HAS_IMAGEIO_FFMPEG:
        try:
            exe = imageio_ffmpeg.get_ffmpeg_exe()
            if exe and os.path.isfile(exe):
                return exe
        except Exception:
            pass
    return None


def _probe_has_audio(path: str, ffmpeg_exe: Optional[str]) -> bool:
    """Check whether a video file contains an audio stream."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=codec_type",
                    "-of",
                    "csv=p=0",
                    path,
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return "audio" in proc.stdout.lower()
        except Exception:
            pass

    if ffmpeg_exe:
        try:
            proc = subprocess.run(
                [ffmpeg_exe, "-i", path],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return "Audio:" in proc.stderr
        except Exception:
            pass
    return False


def load_image_rgb(path: str) -> np.ndarray:
    """Load an image file cleanly as RGB uint8 with EXIF orientation applied."""
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            # Composite alpha images cleanly onto solid black
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
                bg.alpha_composite(rgba)
                rgb = bg.convert("RGB")
            else:
                rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 8 or arr.shape[1] < 8:
                raise MediaValidationError("Image dimensions are too small or invalid.")
            return arr
    except MediaValidationError:
        raise
    except Exception as exc:
        raise MediaValidationError(f"Could not read image file: {exc}") from exc


def inspect_media(path: str) -> MediaInfo:
    """Validate an uploaded/local media path and return metadata."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise MediaValidationError(f"File not found: {path}")
    if p.stat().st_size == 0:
        raise MediaValidationError("The selected file is empty (0 bytes).")

    ext = p.suffix.lower()
    if ext in SUPPORTED_IMAGE_EXTS:
        arr = load_image_rgb(str(p))
        h, w = arr.shape[:2]
        return MediaInfo(
            kind="image",
            path=str(p),
            width=w,
            height=h,
            fps=30.0,
            frame_count=1,
            duration_sec=0.0,
            has_audio=False,
        )

    if ext in SUPPORTED_VIDEO_EXTS:
        if not _HAS_CV2:
            raise MediaValidationError(
                "OpenCV (opencv-python) is required to read video files. "
                "Please install dependencies from requirements.txt."
            )
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            cap.release()
            raise MediaValidationError("Could not open video file. It may be corrupted or unsupported.")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.1 or fps > 240.0:
                fps = 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            ok, first = cap.read()
            if not ok or first is None or first.size == 0:
                raise MediaValidationError("Video file contains no readable frames.")
            if width <= 0 or height <= 0:
                height, width = first.shape[:2]
            if frame_count <= 0:
                frame_count = 1
            duration = float(frame_count) / max(1.0, fps)
        finally:
            cap.release()

        has_audio = _probe_has_audio(str(p), detect_ffmpeg())
        return MediaInfo(
            kind="video",
            path=str(p),
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_sec=duration,
            has_audio=has_audio,
        )

    supported = ", ".join(sorted(SUPPORTED_IMAGE_EXTS | SUPPORTED_VIDEO_EXTS))
    raise MediaValidationError(f"Unsupported file format '{ext}'. Supported: {supported}")


def read_video_frame_at(path: str, progress: float = 0.0) -> np.ndarray:
    """Read a single RGB video frame at normalized timeline position [0, 1]."""
    if not _HAS_CV2:
        raise MediaValidationError("OpenCV is required to scrub video frames.")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise MediaValidationError("Could not open video for frame preview.")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 1:
            target_idx = int(round(np.clip(progress, 0.0, 1.0) * (total - 1)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            # Fallback cleanly to the very first frame if seeking past keyframes failed
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise MediaValidationError("Could not read a frame from the selected video.")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def detect_available_camera() -> Optional[Tuple[int, str]]:
    """Probe local webcam indices/backends and return (index, backend_name) if accessible."""
    if not _HAS_CV2:
        return None
    backends = []
    if hasattr(cv2, "CAP_DSHOW"):
        backends.append(("DSHOW", cv2.CAP_DSHOW))
    if hasattr(cv2, "CAP_MSMF"):
        backends.append(("MSMF", cv2.CAP_MSMF))
    backends.append(("DEFAULT", cv2.CAP_ANY))

    for name, api in backends:
        for idx in (0, 1, 2):
            cap = cv2.VideoCapture(idx, api)
            try:
                if cap.isOpened():
                    for _ in range(3):
                        ok, frm = cap.read()
                        if ok and frm is not None and frm.size > 0:
                            return (idx, name)
            finally:
                cap.release()
    return None


def _open_webcam_capture(camera_index: Optional[int] = None) -> Tuple[object, str]:
    """Open the first working webcam using Windows-friendly backend fallbacks."""
    if not _HAS_CV2:
        raise MediaValidationError("OpenCV (opencv-python) is required for local webcam recording.")

    backends = []
    if hasattr(cv2, "CAP_DSHOW"):
        backends.append(("DirectShow", cv2.CAP_DSHOW))
    if hasattr(cv2, "CAP_MSMF"):
        backends.append(("MediaFoundation", cv2.CAP_MSMF))
    backends.append(("Default", cv2.CAP_ANY))

    indices = [camera_index] if camera_index is not None else [0, 1, 2]
    for name, api in backends:
        for idx in indices:
            cap = cv2.VideoCapture(idx, api)
            if cap.isOpened():
                # Read a few warmup frames so laptop cameras finish auto-exposure
                good = False
                for _ in range(5):
                    ok, frm = cap.read()
                    if ok and frm is not None and frm.size > 0:
                        good = True
                        break
                    time.sleep(0.05)
                if good:
                    return cap, f"{name} (camera {idx})"
            cap.release()

    raise MediaValidationError(
        "No accessible local webcam found for OpenCV. "
        "Please check Windows Settings → Privacy & security → Camera, close other apps using the camera, "
        "or use the **Browser Live Recorder** / **Snapshot** button on the left (works in every browser!)."
    )


def record_webcam_clip(
    output_path: str,
    duration_sec: float = 4.0,
    fps: int = 24,
    camera_index: Optional[int] = None,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> str:
    """Capture a short video clip from the local webcam and encode as browser-playable H.264 MP4."""
    cap, _backend = _open_webcam_capture(camera_index=camera_index)
    raw_tmp = output_path + ".raw.mp4"

    try:
        ret, frame = cap.read()
        if not ret or frame is None:
            raise MediaValidationError("Webcam opened, but no video frames could be captured.")
        h, w = frame.shape[:2]
        # Ensure even dimensions for H.264 yuv420p
        w_even = w & ~1
        h_even = h & ~1
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(raw_tmp, fourcc, float(fps), (w_even, h_even))
        if not writer.isOpened():
            raise MediaValidationError("Could not initialize temporary webcam video writer.")

        target_frames = max(1, int(round(duration_sec * fps)))
        interval = 1.0 / max(1, fps)
        start = time.monotonic()
        written = 0

        try:
            while written < target_frames:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                writer.write(frm[:h_even, :w_even])
                written += 1
                if progress_callback:
                    progress_callback(min(1.0, written / target_frames))
                next_t = start + written * interval
                sleep_s = next_t - time.monotonic()
                if sleep_s > 0.002:
                    time.sleep(sleep_s)
        finally:
            writer.release()

        if written == 0:
            raise MediaValidationError("No frames were recorded from the webcam.")

        # Transcode raw mp4v → browser-playable H.264 MP4 via FFmpeg!
        ffmpeg_exe = detect_ffmpeg()
        if ffmpeg_exe:
            proc = subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i",
                    raw_tmp,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    output_path,
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode == 0 and os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
                try:
                    os.remove(raw_tmp)
                except OSError:
                    pass
                return output_path

        # Fallback if FFmpeg is unavailable
        shutil.move(raw_tmp, output_path)
        return output_path
    finally:
        cap.release()
        if os.path.exists(raw_tmp) and os.path.exists(output_path) and raw_tmp != output_path:
            try:
                os.remove(raw_tmp)
            except OSError:
                pass


def _stream_video_frames(path: str, target_fps: int) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield RGB frames sequentially resampled to target_fps without buffering in RAM."""
    if not _HAS_CV2:
        raise MediaValidationError("OpenCV is required for video decoding.")

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise MediaValidationError("Failed to open video stream.")

    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if src_fps <= 0.1 or src_fps > 240.0:
            src_fps = 30.0
        total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        src_idx = 0
        out_idx = 0
        ok, prev_bgr = cap.read()
        if not ok or prev_bgr is None:
            raise MediaValidationError("Video contains no decodable frames.")

        prev_rgb = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2RGB)
        while True:
            t_out = out_idx / max(1.0, float(target_fps))
            target_src_idx = int(round(t_out * src_fps))
            if total_src > 0 and target_src_idx >= total_src:
                return

            while src_idx < target_src_idx:
                ok, next_bgr = cap.read()
                if not ok or next_bgr is None:
                    return
                prev_rgb = cv2.cvtColor(next_bgr, cv2.COLOR_BGR2RGB)
                src_idx += 1

            yield out_idx, prev_rgb
            out_idx += 1
    finally:
        cap.release()


def _mux_audio_with_ffmpeg(
    ffmpeg_exe: str,
    video_no_audio: str,
    audio_source: str,
    final_output: str,
) -> bool:
    """Copy encoded H.264 video stream and attach AAC audio track from source."""
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        video_no_audio,
        "-i",
        audio_source,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        final_output,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        return proc.returncode == 0 and os.path.isfile(final_output) and os.path.getsize(final_output) > 0
    except Exception:
        return False


class AsciiMotionPipeline:
    """End-to-end streaming pipeline connecting detection, ASCII, animation, FX, and encoding."""

    def __init__(
        self,
        ascii_cfg: Optional[AsciiConfig] = None,
        anim_cfg: Optional[AnimationConfig] = None,
        fx_cfg: Optional[EffectsConfig] = None,
        export_cfg: Optional[ExportSettings] = None,
    ) -> None:
        self.ascii_cfg = ascii_cfg or AsciiConfig()
        self.anim_cfg = anim_cfg or AnimationConfig()
        self.fx_cfg = fx_cfg or EffectsConfig()
        self.export_cfg = export_cfg or ExportSettings()

        self.renderer = AsciiRenderer()
        self.fx = VisualEffectsProcessor(self.fx_cfg)
        self.anim = AnimationEngine(self.anim_cfg)
        self.converter = AsciiConverter(self.ascii_cfg)

    def _make_detectors(self, detect_every_n: int = 1) -> Tuple[Optional[FaceDetector], Optional[BodyDetector]]:
        if self.ascii_cfg.mode == "body":
            return None, BodyDetector(isolate_subject=self.ascii_cfg.isolate_subject)
        return FaceDetector(isolate_subject=self.ascii_cfg.isolate_subject, detect_every_n=detect_every_n), None

    def _convert_rgb(
        self,
        rgb_frame: np.ndarray,
        face_det: Optional[FaceDetector],
        body_det: Optional[BodyDetector],
        disable_temporal: bool = False,
    ) -> AsciiFrameData:
        face_res = face_det.detect(rgb_frame) if face_det is not None else None
        body_res = body_det.detect(rgb_frame) if body_det is not None else None
        return self.converter.convert_frame(
            rgb_frame,
            face_res=face_res,
            body_res=body_res,
            disable_temporal=disable_temporal,
        )

    def render_single_preview(
        self,
        rgb_frame: np.ndarray,
        progress: float = 0.72,
        total_frames: int = 150,
        preview_max_dim: int = 1440,
    ) -> np.ndarray:
        """Render a crisp single preview frame at normalized timeline position `progress`."""
        out_w = self.export_cfg.output_width
        out_h = self.export_cfg.output_height
        scale = min(1.0, float(preview_max_dim) / max(out_w, out_h))
        pw = max(240, int(round(out_w * scale)) & ~1)
        ph = max(240, int(round(out_h * scale)) & ~1)

        face_det, body_det = self._make_detectors()
        try:
            self.converter.reset_temporal_state()
            ascii_data = self._convert_rgb(rgb_frame, face_det, body_det, disable_temporal=True)
        finally:
            if face_det:
                face_det.close()
            if body_det:
                body_det.close()

        f_idx = int(round(np.clip(progress, 0.0, 1.0) * max(1, total_frames - 1)))
        anim_res = self.anim.apply(ascii_data, f_idx, total_frames, fps=float(self.export_cfg.fps))
        base_img = self.renderer.render(
            ascii_data,
            anim_res,
            output_width=pw,
            output_height=ph,
            theme=self.fx_cfg.theme,
            background_style=self.fx_cfg.background_style,
            frame_idx=f_idx,
            total_frames=total_frames,
            fps=float(self.export_cfg.fps),
        )
        return self.fx.apply(
            base_img,
            frame_idx=f_idx,
            glitch_slices=anim_res.glitch_slices,
            rgb_split_px=anim_res.rgb_split_px,
            flicker_gain=anim_res.flicker_gain,
        )

    def render_high_res_image(
        self,
        rgb_frame: np.ndarray,
        progress: float = 0.85,
        total_frames: int = 150,
    ) -> np.ndarray:
        """Render a full-resolution crystal-clear ASCII PNG frame at exact export dimensions."""
        return self.render_single_preview(
            rgb_frame,
            progress=progress,
            total_frames=total_frames,
            preview_max_dim=max(self.export_cfg.output_width, self.export_cfg.output_height),
        )

    def frame_to_ascii_text(
        self,
        rgb_frame: np.ndarray,
        progress: float = 0.85,
        total_frames: int = 150,
    ) -> str:
        """Convert one RGB frame into genuine plain-text ASCII lines."""
        face_det, body_det = self._make_detectors(detect_every_n=1)
        try:
            self.converter.reset_temporal_state()
            ascii_data = self._convert_rgb(rgb_frame, face_det, body_det, disable_temporal=True)
        finally:
            if face_det:
                face_det.close()
            if body_det:
                body_det.close()

        f_idx = int(round(np.clip(progress, 0.0, 1.0) * max(1, total_frames - 1)))
        anim_res = self.anim.apply(ascii_data, f_idx, total_frames, fps=float(self.export_cfg.fps))
        lut = ascii_data.palette_chars
        max_i = len(lut) - 1
        idx = np.clip(anim_res.char_indices, 0, max_i)
        return "\n".join("".join(lut[c] for c in row) for row in idx)

    def export_ascii_text_video(
        self,
        media_info: MediaInfo,
        max_frames: int = 90,
        target_fps: int = 12,
    ) -> str:
        """Export an image or video as a clean plain-text ASCII (.txt) frame sequence."""
        if media_info.kind == "image":
            return self.frame_to_ascii_text(load_image_rgb(media_info.path), progress=0.85, total_frames=60)

        face_det, body_det = self._make_detectors(detect_every_n=4)
        self.converter.reset_temporal_state()
        blocks = []
        try:
            for f_idx, src_rgb in _stream_video_frames(media_info.path, target_fps=max(1, target_fps)):
                if f_idx >= max_frames:
                    break
                ascii_data = self._convert_rgb(src_rgb, face_det, body_det, disable_temporal=False)
                lut = ascii_data.palette_chars
                max_i = len(lut) - 1
                idx = np.clip(ascii_data.char_indices, 0, max_i)
                ts = float(f_idx) / max(1.0, float(target_fps))
                lines = "\n".join("".join(lut[c] for c in row) for row in idx)
                blocks.append(f"=== FRAME {f_idx + 1:04d} @ {ts:05.2f}s ===\n{lines}")
        finally:
            if face_det:
                face_det.close()
            if body_det:
                body_det.close()
        return "\n\n".join(blocks)

    def render_video_preview(
        self,
        media_info: MediaInfo,
        output_path: str,
        preview_max_dim: int = 720,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> RenderResult:
        """Render a fast, exact-length animated ASCII MP4 preview with original audio.

        Optimized to finish in roughly real-time (same duration as the source video
        or faster) using keyframe tracking, ultrafast H.264 preset, and crisp 720p
        aspect-preserving preview dimensions.
        """
        src_w, src_h = max(16, media_info.width), max(16, media_info.height)
        scale = min(1.0, float(preview_max_dim) / max(src_w, src_h))
        pw = max(320, int(round(src_w * scale)) & ~1)
        ph = max(320, int(round(src_h * scale)) & ~1)

        # Match source video FPS capped gently at 24-30 FPS for real-time speed
        if media_info.kind == "video":
            preview_fps = int(np.clip(round(media_info.fps), 15, 24))
        else:
            preview_fps = 24

        fast_export = ExportSettings(
            output_width=pw,
            output_height=ph,
            fps=preview_fps,
            preserve_audio=self.export_cfg.preserve_audio,
            image_duration_sec=self.export_cfg.image_duration_sec,
            crf=21,
            preset="ultrafast",
        )
        fast_pipe = AsciiMotionPipeline(
            ascii_cfg=self.ascii_cfg,
            anim_cfg=self.anim_cfg,
            fx_cfg=self.fx_cfg,
            export_cfg=fast_export,
        )
        return fast_pipe.render_to_mp4(
            media_info,
            output_path,
            progress_callback=progress_callback,
            detect_every_n=5,
        )

    def render_to_mp4(
        self,
        media_info: MediaInfo,
        output_path: str,
        progress_callback: Optional[ProgressCallback] = None,
        detect_every_n: int = 4,
    ) -> RenderResult:
        """Stream-render an image or video into an H.264 MP4 file with optional audio."""
        t_start = time.monotonic()
        exp = self.export_cfg
        out_w = int(exp.output_width) & ~1  # H.264 yuv420p requires even dimensions
        out_h = int(exp.output_height) & ~1
        fps = int(exp.fps)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        if media_info.kind == "image":
            total_frames = max(1, int(round(max(1.0, exp.image_duration_sec) * fps)))
        else:
            total_frames = max(1, int(round(max(0.1, media_info.duration_sec) * fps)))

        ffmpeg_exe = detect_ffmpeg()
        use_ffmpeg = ffmpeg_exe is not None
        temp_video_path = output_path
        want_audio = bool(exp.preserve_audio and media_info.kind == "video" and media_info.has_audio and use_ffmpeg)

        tmp_fd = None
        if want_audio:
            tmp_fd, temp_video_path = tempfile.mkstemp(suffix="_noaudio.mp4")
            os.close(tmp_fd)

        ff_proc: Optional[subprocess.Popen[bytes]] = None
        cv_writer = None
        encoder_name = f"ffmpeg (libx264/{exp.preset})" if use_ffmpeg else "opencv (mp4v)"
        warning: Optional[str] = None

        face_det, body_det = self._make_detectors(detect_every_n=max(1, detect_every_n))
        self.converter.reset_temporal_state()
        frames_written = 0

        try:
            if use_ffmpeg and ffmpeg_exe is not None:
                cmd = [
                    ffmpeg_exe,
                    "-y",
                    "-f",
                    "rawvideo",
                    "-vcodec",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{out_w}x{out_h}",
                    "-r",
                    str(fps),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-profile:v",
                    "high",
                    "-preset",
                    exp.preset,
                    "-crf",
                    str(exp.crf),
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    temp_video_path,
                ]
                ff_proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            elif _HAS_CV2:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                cv_writer = cv2.VideoWriter(temp_video_path, fourcc, float(fps), (out_w, out_h))
                if not cv_writer.isOpened():
                    raise MediaValidationError("Neither FFmpeg nor OpenCV VideoWriter could create MP4 output.")
                warning = (
                    "FFmpeg was not found, so OpenCV mp4v fallback was used. "
                    "Install imageio-ffmpeg or system FFmpeg for H.264 browser/Reels playback."
                )
            else:
                raise MediaValidationError(
                    "No video encoder available. Install imageio-ffmpeg (or FFmpeg) and opencv-python."
                )

            def _write_frame(rgb: np.ndarray) -> None:
                if ff_proc is not None and ff_proc.stdin is not None:
                    try:
                        ff_proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
                    except BrokenPipeError as exc:
                        stderr_tail = ""
                        if ff_proc.stderr is not None:
                            try:
                                stderr_tail = ff_proc.stderr.read().decode("utf-8", errors="ignore")[-400:]
                            except Exception:
                                pass
                        raise MediaValidationError(f"FFmpeg encoder stopped unexpectedly: {stderr_tail}") from exc
                elif cv_writer is not None and _HAS_CV2:
                    cv_writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

            if media_info.kind == "image":
                src_rgb = load_image_rgb(media_info.path)
                # Run detection & ASCII conversion ONCE for static portraits (huge speedup!)
                ascii_data = self._convert_rgb(src_rgb, face_det, body_det, disable_temporal=True)
                preview_stride = max(1, total_frames // 20)
                for f_idx in range(total_frames):
                    anim_res = self.anim.apply(ascii_data, f_idx, total_frames, fps=float(fps))
                    base_rgb = self.renderer.render(
                        ascii_data,
                        anim_res,
                        output_width=out_w,
                        output_height=out_h,
                        theme=self.fx_cfg.theme,
                        background_style=self.fx_cfg.background_style,
                        frame_idx=f_idx,
                        total_frames=total_frames,
                        fps=float(fps),
                    )
                    final_rgb = self.fx.apply(
                        base_rgb,
                        frame_idx=f_idx,
                        glitch_slices=anim_res.glitch_slices,
                        rgb_split_px=anim_res.rgb_split_px,
                        flicker_gain=anim_res.flicker_gain,
                    )
                    _write_frame(final_rgb)
                    frames_written += 1

                    if progress_callback:
                        thumb = final_rgb if (f_idx % preview_stride == 0 or f_idx == total_frames - 1) else None
                        progress_callback(
                            frames_written,
                            total_frames,
                            f"Rendering frame {frames_written}/{total_frames}",
                            thumb,
                        )
            else:
                preview_stride = max(1, total_frames // 20)
                # Disable unintended flicker during normal modes; Glitch mode adds its own spikes
                for f_idx, src_rgb in _stream_video_frames(media_info.path, target_fps=fps):
                    ascii_data = self._convert_rgb(src_rgb, face_det, body_det, disable_temporal=False)
                    # Grow total_frames safely if container metadata underestimated length
                    dyn_total = max(total_frames, f_idx + 1)
                    anim_res = self.anim.apply(ascii_data, f_idx, dyn_total, fps=float(fps))
                    base_rgb = self.renderer.render(
                        ascii_data,
                        anim_res,
                        output_width=out_w,
                        output_height=out_h,
                        theme=self.fx_cfg.theme,
                        background_style=self.fx_cfg.background_style,
                        frame_idx=f_idx,
                        total_frames=dyn_total,
                        fps=float(fps),
                    )
                    final_rgb = self.fx.apply(
                        base_rgb,
                        frame_idx=f_idx,
                        glitch_slices=anim_res.glitch_slices,
                        rgb_split_px=anim_res.rgb_split_px,
                        flicker_gain=anim_res.flicker_gain,
                    )
                    _write_frame(final_rgb)
                    frames_written += 1

                    if progress_callback:
                        thumb = final_rgb if (f_idx % preview_stride == 0) else None
                        progress_callback(
                            min(frames_written, dyn_total),
                            dyn_total,
                            f"Processing frame {frames_written}/{dyn_total}",
                            thumb,
                        )

            if ff_proc is not None:
                if ff_proc.stdin:
                    ff_proc.stdin.close()
                _, stderr_bytes = ff_proc.communicate(timeout=300)
                if ff_proc.returncode != 0:
                    err_msg = stderr_bytes.decode("utf-8", errors="ignore")[-500:]
                    raise MediaValidationError(f"FFmpeg encoding failed: {err_msg}")
            if cv_writer is not None:
                cv_writer.release()
                cv_writer = None

            if frames_written == 0:
                raise MediaValidationError("No output frames were produced from the input media.")

            audio_ok = False
            if want_audio and ffmpeg_exe is not None:
                if progress_callback:
                    progress_callback(frames_written, frames_written, "Muxing original audio track...", None)
                audio_ok = _mux_audio_with_ffmpeg(ffmpeg_exe, temp_video_path, media_info.path, output_path)
                if not audio_ok:
                    shutil.move(temp_video_path, output_path)
                    warning = "Video rendered cleanly, but the original audio track could not be muxed."
                else:
                    try:
                        os.remove(temp_video_path)
                    except OSError:
                        pass

            return RenderResult(
                output_path=output_path,
                encoder=encoder_name,
                frames_written=frames_written,
                fps=fps,
                width=out_w,
                height=out_h,
                duration_sec=float(frames_written) / max(1.0, float(fps)),
                audio_preserved=audio_ok,
                render_time_sec=max(0.01, time.monotonic() - t_start),
                warning=warning,
            )

        except Exception:
            if ff_proc is not None:
                try:
                    ff_proc.kill()
                except Exception:
                    pass
            if cv_writer is not None:
                try:
                    cv_writer.release()
                except Exception:
                    pass
            if want_audio and os.path.exists(temp_video_path) and temp_video_path != output_path:
                try:
                    os.remove(temp_video_path)
                except OSError:
                    pass
            raise
        finally:
            if face_det:
                face_det.close()
            if body_det:
                body_det.close()
