"""Adaptive video-to-ASCII conversion engine.

Designed specifically for recognizable human portraits and full-body footage on
retro dark terminal / LED displays. Preserves facial landmarks (eyes, eyebrows,
nose, lips, hairline) and body outlines using adaptive contrast mapping,
edge enhancement, subject-aware normalization, and temporal hysteresis to avoid
flicker between video frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from body_detector import BodyDetectionResult
from face_detector import FaceDetectionResult

try:
    import cv2  # type: ignore

    _HAS_CV2 = True
except Exception:
    cv2 = None
    _HAS_CV2 = False

try:
    from scipy.ndimage import gaussian_filter, sobel  # type: ignore

    _HAS_SCIPY = True
except Exception:
    gaussian_filter = None
    sobel = None
    _HAS_SCIPY = False


PALETTES: Dict[str, str] = {
    "Calibrated Portrait (Smooth)": "@%#*+=-:. ",
    "Classic (@#$%&*+=-:. )": "@#$%&*+=-:. ",
    "Detailed Portrait (70 chars)": "$@B%8&WM#*oahkbdpqwmZO0QLCJUYXzcvunxrjft/\\|()1{}[]?-_+~<>i!lI;:,\"^`'. ",
    "Retro Minimal (@#%*+=-:. )": "@#%*+=-:. ",
    "LED Blocks (█▓▒░ )": "█▓▒░ ",
    "Cyber Binary (01:. )": "01:. ",
    "Matrix Code (@#01$%&*+=-:. )": "@#01$%&*+=-:. ",
}


# Normalized 4x4 Bayer ordered dithering matrix in [-0.5, +0.5].
# Deterministic (zero temporal flicker on videos!) and eliminates flat grey banding
# across cheeks, foreheads, and shadows for magazine-grade ASCII portraits.
_BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
    - 0.5
)


@dataclass
class AsciiConfig:
    """Parameters governing frame-to-ASCII conversion."""

    cols: int = 160
    density: float = 1.06
    palette: str = "@#$%&*+=-:. "
    mode: str = "face"  # "face" or "body"
    polarity: str = "bright_on_dark"  # "adaptive_portrait", "bright_on_dark", "dark_ink"
    char_aspect_ratio: float = 0.52  # width / height of a rendered monospace glyph
    edge_boost: float = 0.30
    contrast: float = 1.24
    adaptive_clahe: bool = True
    isolate_subject: bool = True
    crop_to_subject: bool = False
    temporal_stability: float = 0.06  # hysteresis threshold to stop inter-frame flicker
    eye_detail_boost: float = 0.52
    dithering: float = 0.045  # subtle Bayer ordered dithering to eliminate tonal banding
    directional_edges: bool = True  # smart / \ | - contour strokes along sharp edges


@dataclass
class AsciiFrameData:
    """Compact array representation of one converted ASCII frame."""

    char_indices: np.ndarray  # int32 (rows, cols) into palette_chars
    brightness: np.ndarray  # float32 (rows, cols) in [0, 1]
    edge_map: np.ndarray  # float32 (rows, cols) in [0, 1]
    subject_mask: np.ndarray  # float32 (rows, cols) in [0, 1]
    eye_mask: np.ndarray  # float32 (rows, cols) in [0, 1]
    eye_centers_grid: List[Tuple[float, float]]  # (row, col)
    subject_center_grid: Tuple[float, float]  # (row, col)
    source_aspect: float  # pixel width / pixel height of framed crop
    palette_chars: str  # ordered sparse/dark -> dense/bright (index 0 is space)


def _normalize_palette(palette: str) -> str:
    """Normalize user palette into sparse->dense ordering (space at index 0)."""
    cleaned = palette if palette else "@#$%&*+=-:. "
    if len(cleaned) < 2:
        cleaned = "@. "
    # Users pass palettes in classic dense->sparse order like "@#$%&*+=-:. "
    # Reverse so index 0 is blank space (darkest background) and index N-1 is densest glyph.
    if cleaned[0] != " " and cleaned[-1] == " ":
        sparse_to_dense = cleaned[::-1]
    elif cleaned[0] == " ":
        sparse_to_dense = cleaned
    else:
        sparse_to_dense = " " + cleaned[::-1]
    return sparse_to_dense


def _to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 image to float32 perceptual luminance in [0, 1]."""
    if _HAS_CV2:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return gray.astype(np.float32) / 255.0
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0


def _resize_gray(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize 2D float32 array with area downsampling for anti-aliased ASCII cells."""
    if arr.shape == (out_h, out_w):
        return arr.astype(np.float32, copy=False)
    if _HAS_CV2:
        interp = cv2.INTER_AREA if (out_h < arr.shape[0] or out_w < arr.shape[1]) else cv2.INTER_LINEAR
        return cv2.resize(arr.astype(np.float32), (out_w, out_h), interpolation=interp)
    from PIL import Image

    pil = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L")
    resample = Image.BOX if (out_h < arr.shape[0] or out_w < arr.shape[1]) else Image.BILINEAR
    pil = pil.resize((out_w, out_h), resample)
    return np.asarray(pil, dtype=np.float32) / 255.0


def _gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.1:
        return arr
    if _HAS_CV2:
        k = max(3, int(round(sigma * 4)) | 1)
        return cv2.GaussianBlur(arr.astype(np.float32), (k, k), sigmaX=sigma)
    if _HAS_SCIPY:
        return gaussian_filter(arr.astype(np.float32), sigma=sigma).astype(np.float32)
    return arr


def _sobel_mag_and_angle(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute normalized Sobel edge magnitude in [0, 1] and gradient angle in radians."""
    if _HAS_CV2:
        gx = cv2.Sobel(arr, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(arr, cv2.CV_32F, 0, 1, ksize=3)
    elif _HAS_SCIPY:
        gx = sobel(arr, axis=1).astype(np.float32)
        gy = sobel(arr, axis=0).astype(np.float32)
    else:
        gy, gx = np.gradient(arr.astype(np.float32))
    mag = np.sqrt(gx * gx + gy * gy)
    p99 = float(np.percentile(mag, 99.0)) if mag.size else 1.0
    norm_mag = np.zeros_like(arr, dtype=np.float32) if p99 < 1e-6 else np.clip(mag / p99, 0.0, 1.0).astype(np.float32)
    angle = np.arctan2(gy, gx).astype(np.float32)
    return norm_mag, angle


def _sobel_magnitude(arr: np.ndarray) -> np.ndarray:
    mag, _ = _sobel_mag_and_angle(arr)
    return mag


def _apply_clahe_masked(gray: np.ndarray, mask: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Enhance local facial/body contrast with CLAHE without amplifying background noise."""
    if _HAS_CV2:
        u8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        enhanced = clahe.apply(u8).astype(np.float32) / 255.0
        return gray * (1.0 - mask * 0.55) + enhanced * (mask * 0.55)
    # Fallback: unsharp mask inside foreground
    blur = _gaussian_blur(gray, sigma=max(1.5, min(gray.shape) * 0.015))
    detail = gray - blur
    return np.clip(gray + detail * 0.9 * mask, 0.0, 1.0).astype(np.float32)


def _compute_crop_box(
    h: int,
    w: int,
    mode: str,
    face_res: Optional[FaceDetectionResult],
    body_res: Optional[BodyDetectionResult],
    crop_to_subject: bool,
) -> Tuple[int, int, int, int]:
    """Optionally frame the subject cleanly for face-only or full-body processing."""
    if not crop_to_subject:
        return (0, 0, w, h)

    if mode == "face" and face_res is not None:
        fx, fy, fw, fh = face_res.bbox
        # Frame head + hair + collar comfortably around detected face
        pad_x = fw * 0.42
        pad_top = fh * 0.58
        pad_bot = fh * 0.48
        x0 = max(0, int(fx - pad_x))
        y0 = max(0, int(fy - pad_top))
        x1 = min(w, int(fx + fw + pad_x))
        y1 = min(h, int(fy + fh + pad_bot))
        if x1 - x0 > 32 and y1 - y0 > 32:
            return (x0, y0, x1 - x0, y1 - y0)

    if mode == "body" and body_res is not None and body_res.found:
        bx, by, bw, bh = body_res.bbox
        pad_x = max(16.0, bw * 0.14)
        pad_y = max(16.0, bh * 0.08)
        x0 = max(0, int(bx - pad_x))
        y0 = max(0, int(by - pad_y))
        x1 = min(w, int(bx + bw + pad_x))
        y1 = min(h, int(by + bh + pad_y))
        if x1 - x0 > 32 and y1 - y0 > 32:
            return (x0, y0, x1 - x0, y1 - y0)

    return (0, 0, w, h)


class AsciiConverter:
    """High-fidelity adaptive ASCII portrait and full-body converter."""

    def __init__(self, config: Optional[AsciiConfig] = None) -> None:
        self.config = config or AsciiConfig()
        self._prev_intensity: Optional[np.ndarray] = None
        self._prev_indices: Optional[np.ndarray] = None

    def reset_temporal_state(self) -> None:
        """Clear previous-frame stabilization buffers (call before a new video)."""
        self._prev_intensity = None
        self._prev_indices = None

    def convert_frame(
        self,
        rgb_frame: np.ndarray,
        face_res: Optional[FaceDetectionResult] = None,
        body_res: Optional[BodyDetectionResult] = None,
        disable_temporal: bool = False,
    ) -> AsciiFrameData:
        """Convert one RGB frame into an ASCII grid with brightness and feature maps."""
        cfg = self.config
        h, w = rgb_frame.shape[:2]
        palette_chars = _normalize_palette(cfg.palette)
        n_chars = len(palette_chars)

        # Compute framing crop
        cx0, cy0, cw, ch = _compute_crop_box(
            h, w, cfg.mode, face_res, body_res, cfg.crop_to_subject
        )
        cropped_rgb = rgb_frame[cy0 : cy0 + ch, cx0 : cx0 + cw]

        # Compute target ASCII grid dimensions preserving aspect ratio
        cols = int(np.clip(cfg.cols, 28, 340))
        source_aspect = float(cw) / max(1.0, float(ch))
        # Since each monospace character is taller than wide (char_aspect_ratio < 1),
        # rows = cols * (ch / cw) * char_aspect_ratio
        rows = max(16, int(round(cols * (ch / max(1.0, cw)) * cfg.char_aspect_ratio)))

        # Prepare foreground subject mask, face weight, and eye mask
        if cfg.mode == "face" and face_res is not None:
            raw_mask = face_res.mask[cy0 : cy0 + ch, cx0 : cx0 + cw]
            raw_face_w = face_res.face_weight_map[cy0 : cy0 + ch, cx0 : cx0 + cw]
            raw_eye_m = face_res.eye_mask[cy0 : cy0 + ch, cx0 : cx0 + cw]
        elif cfg.mode == "body" and body_res is not None:
            raw_mask = body_res.mask[cy0 : cy0 + ch, cx0 : cx0 + cw]
            raw_face_w = np.zeros((ch, cw), dtype=np.float32)
            raw_eye_m = np.zeros((ch, cw), dtype=np.float32)
        else:
            raw_mask = np.ones((ch, cw), dtype=np.float32)
            raw_face_w = np.zeros((ch, cw), dtype=np.float32)
            raw_eye_m = np.zeros((ch, cw), dtype=np.float32)

        if not cfg.isolate_subject:
            raw_mask = np.ones((ch, cw), dtype=np.float32)

        # Downsample to 2x grid working resolution BEFORE CLAHE, Gaussian blur, and Sobel!
        # Since the final ASCII grid is (rows x cols), processing at ~2x Nyquist preserves
        # full facial/edge fidelity while running ~30-50x faster on 1080p/4K videos.
        work_w = min(cw, max(cols * 2, 160))
        work_h = min(ch, max(rows * 2, int(round(work_w * (ch / max(1.0, cw))))))
        if _HAS_CV2 and (work_w < cw or work_h < ch):
            work_rgb = cv2.resize(cropped_rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
            work_mask = cv2.resize(raw_mask.astype(np.float32), (work_w, work_h), interpolation=cv2.INTER_AREA)
            work_face_w = cv2.resize(raw_face_w.astype(np.float32), (work_w, work_h), interpolation=cv2.INTER_LINEAR)
            work_eye_m = cv2.resize(raw_eye_m.astype(np.float32), (work_w, work_h), interpolation=cv2.INTER_LINEAR)
        else:
            work_rgb = cropped_rgb
            work_mask = raw_mask
            work_face_w = raw_face_w
            work_eye_m = raw_eye_m

        gray_full = _to_grayscale(work_rgb)

        # Subject-aware adaptive contrast enhancement (CLAHE + gentle sharpening)
        if cfg.adaptive_clahe:
            gray_enh = _apply_clahe_masked(gray_full, work_mask, clip_limit=2.1)
        else:
            gray_enh = gray_full

        # Mild unsharp mask so eyebrows, eyes, nostrils, lips, and hair strands stay crisp
        blur_base = _gaussian_blur(gray_enh, sigma=max(0.7, min(work_h, work_w) * 0.008))
        sharp_weight = 0.55 + 0.55 * work_face_w + cfg.eye_detail_boost * work_eye_m
        gray_sharp = np.clip(gray_enh + (gray_enh - blur_base) * sharp_weight, 0.0, 1.0)

        # Extract edge magnitude & direction at working resolution before final grid downsampling
        edge_full, edge_angle_full = _sobel_mag_and_angle(gray_sharp)
        if cfg.mode == "body" and body_res is not None:
            sil_crop = body_res.silhouette_edges[cy0 : cy0 + ch, cx0 : cx0 + cw]
            if _HAS_CV2 and (work_w < cw or work_h < ch):
                sil_crop = cv2.resize(sil_crop.astype(np.float32), (work_w, work_h), interpolation=cv2.INTER_AREA)
            edge_full = np.clip(np.maximum(edge_full, sil_crop * 0.95), 0.0, 1.0)

        # Downsample cleanly to ASCII character grid
        grid_gray = _resize_gray(gray_sharp, rows, cols)
        grid_mask = _resize_gray(work_mask, rows, cols)
        grid_face = _resize_gray(work_face_w, rows, cols)
        grid_eye = _resize_gray(work_eye_m, rows, cols)
        grid_edge = _resize_gray(edge_full, rows, cols)
        # Angle maps best via nearest sampling to avoid averaging -pi/+pi wrap-around
        if _HAS_CV2:
            grid_angle = cv2.resize(edge_angle_full, (cols, rows), interpolation=cv2.INTER_NEAREST)
        else:
            ys_a = np.linspace(0, edge_angle_full.shape[0] - 1, rows).astype(np.int32)
            xs_a = np.linspace(0, edge_angle_full.shape[1] - 1, cols).astype(np.int32)
            grid_angle = edge_angle_full[ys_a[:, None], xs_a[None, :]]

        # Foreground percentile normalization for balanced exposure across lighting conditions
        fg_vals = grid_gray[grid_mask > 0.35]
        if fg_vals.size > 32:
            p_lo = float(np.percentile(fg_vals, 2.0))
            p_hi = float(np.percentile(fg_vals, 98.5))
            if p_hi - p_lo > 0.12:
                norm_gray = np.clip((grid_gray - p_lo) / (p_hi - p_lo), 0.0, 1.0)
            else:
                norm_gray = grid_gray.copy()
        else:
            norm_gray = grid_gray.copy()

        # Contrast curve centered around mid-tones
        c = float(np.clip(cfg.contrast, 0.5, 2.2))
        norm_gray = np.clip((norm_gray - 0.5) * c + 0.5, 0.0, 1.0)

        # Polarity mapping tuned for glowing ASCII on pure black background
        if cfg.polarity == "dark_ink":
            # Dark areas (hair, eyes, brows, suit) become brightest dense chars
            tone = 1.0 - norm_gray
            tone = np.clip(tone + grid_edge * cfg.edge_boost * 0.45, 0.0, 1.0)
        elif cfg.polarity == "bright_on_dark":
            # Classic photographic luminance mapping (light skin -> dense glowing chars)
            tone = norm_gray.copy()
            # Keep structural lines subtly visible
            tone = np.clip(tone + grid_edge * cfg.edge_boost * 0.25, 0.0, 1.0)
        else:
            # "adaptive_portrait" (recommended default!):
            # - Skin, cheeks, forehead, sclera, white shirt glow clearly & recognizably
            # - Eyes, eyebrows, nostrils, lip line, mustache/beard stay sculpted and distinct
            # - Dark hair, suit lapels & body silhouettes receive delicate structural edge glyphs
            #   so the entire human silhouette pops dramatically against pitch black!
            tone = norm_gray.copy()

            # Protect crisp dark features inside the face (pupils, eyebrows, nostrils, lip seam)
            dark_feature = np.clip((0.36 - norm_gray) / 0.36, 0.0, 1.0)
            # Outside immediate eye/brow core, give dark hair/clothes a refined contour + faint fill
            non_eye_fg = np.clip(grid_mask * (1.0 - grid_eye * 0.85), 0.0, 1.0)
            hair_or_suit_floor = non_eye_fg * dark_feature * 0.16 * (1.0 - grid_face * 0.55)
            # Attenuate edge boost strictly on the outer background transition so silhouettes stay silky
            interior_mask = np.clip((grid_mask - 0.35) / 0.50, 0.0, 1.0)
            contour_boost = grid_edge * cfg.edge_boost * (0.55 + 0.45 * interior_mask) * (0.28 + 0.72 * interior_mask)

            # Subtle dark-region shimmer from fine edges so dark hair curls & suit lapels read cleanly
            tone = np.clip(tone + hair_or_suit_floor + contour_boost * (0.35 + 0.65 * dark_feature), 0.0, 1.0)

            # Carve crisp eye pupils & eyebrows inside eye mask so gaze remains unmistakable
            eye_contrast = np.clip((grid_gray - 0.34) * (1.0 + cfg.eye_detail_boost * 1.4) + 0.34, 0.0, 1.0)
            tone = tone * (1.0 - grid_eye * 0.45) + eye_contrast * (grid_eye * 0.45)

        # Apply character density multiplier (gamma + gain)
        density = float(np.clip(cfg.density, 0.30, 1.85))
        gamma = 1.0 / np.clip(density, 0.45, 1.75)
        tone = np.power(np.clip(tone, 0.0, 1.0), gamma)

        # Strictly isolate background to pitch black (space char)
        tone = tone * np.clip((grid_mask - 0.08) / 0.25, 0.0, 1.0)

        # Suppress tiny isolated speckles in near-black zones
        tone[tone < 0.045] = 0.0

        # Deterministic 4x4 Bayer ordered dithering eliminates flat tonal banding
        # across cheeks, foreheads & midtones with ZERO inter-frame video flicker!
        if cfg.dithering > 0.002:
            dither_tile = np.tile(_BAYER_4X4, ((rows + 3) // 4, (cols + 3) // 4))[:rows, :cols]
            fg_dither = (grid_mask > 0.18) & (tone > 0.06) & (tone < 0.96)
            tone_quant = np.where(fg_dither, np.clip(tone + dither_tile * float(cfg.dithering), 0.0, 1.0), tone)
        else:
            tone_quant = tone

        # Temporal stability (hysteresis dead-zone prevents annoying video flicker)
        use_hysteresis = (
            not disable_temporal
            and cfg.temporal_stability > 0.005
            and self._prev_intensity is not None
            and self._prev_intensity.shape == tone.shape
            and self._prev_indices is not None
            and self._prev_indices.shape == tone.shape
        )

        if use_hysteresis:
            delta = np.abs(tone - self._prev_intensity)  # type: ignore[operator]
            keep = delta < cfg.temporal_stability
            stabilized = np.where(keep, self._prev_intensity, tone)
            blend = np.where(delta < cfg.temporal_stability * 2.2, 0.35, 1.0).astype(np.float32)
            tone = (1.0 - blend) * self._prev_intensity + blend * stabilized  # type: ignore[operator]
            tone_quant = np.where(keep, self._prev_intensity, tone_quant)  # type: ignore[arg-type]

        # Quantize brightness to palette character indices
        char_indices = np.rint(tone_quant * (n_chars - 1)).astype(np.int32)
        char_indices = np.clip(char_indices, 0, n_chars - 1)

        # Smart directional contour strokes along sharp edges (jawline, brows, collar, lapels, tie)
        # Only appends the 4 edge symbols to the active palette when enabled.
        if cfg.directional_edges and n_chars >= 6 and ("|" not in palette_chars or "/" not in palette_chars):
            edge_chars = "-|/\\"
            base_len = len(palette_chars)
            palette_chars = palette_chars + edge_chars
            idx_h, idx_v, idx_s, idx_b = base_len, base_len + 1, base_len + 2, base_len + 3
        elif cfg.directional_edges and n_chars >= 6:
            idx_h = palette_chars.find("-")
            idx_v = palette_chars.find("|")
            idx_s = palette_chars.find("/")
            idx_b = palette_chars.find("\\")
        else:
            idx_h = idx_v = idx_s = idx_b = -1

        if cfg.directional_edges and min(idx_h, idx_v, idx_s, idx_b) >= 0:
            # Apply directional strokes only on strong edges where silhouette reads unmistakably
            strong_edge = (grid_edge > 0.56) & (grid_mask > 0.38) & (tone > 0.08) & (tone < 0.86)
            if np.any(strong_edge):
                # Tangent direction is perpendicular to gradient vector (angle + pi/2)
                tang = (np.rad2deg(grid_angle) + 90.0) % 180.0
                dir_idx = np.full((rows, cols), idx_h, dtype=np.int32)
                dir_idx[(tang >= 22.5) & (tang < 67.5)] = idx_b   # \ (top-left -> bottom-right in image y-down)
                dir_idx[(tang >= 67.5) & (tang < 112.5)] = idx_v  # |
                dir_idx[(tang >= 112.5) & (tang < 157.5)] = idx_s # /
                char_indices = np.where(strong_edge, dir_idx, char_indices)

        if use_hysteresis:
            delta = np.abs(tone - self._prev_intensity)  # type: ignore[operator]
            keep_idx = (delta < cfg.temporal_stability * 1.15) & (grid_mask > 0.1)
            if (
                self._prev_indices is not None
                and self._prev_indices.size > 0
                and int(np.max(self._prev_indices)) < len(palette_chars)
            ):
                char_indices = np.where(keep_idx, self._prev_indices, char_indices)

        # Never place visible glyphs in pure background cells
        char_indices[grid_mask <= 0.06] = 0
        brightness = np.clip(tone, 0.0, 1.0).astype(np.float32)
        brightness[char_indices == 0] = 0.0

        if not disable_temporal:
            self._prev_intensity = brightness.copy()
            self._prev_indices = char_indices.copy()

        # Map detected eye centers & subject center into grid coordinates (row, col)
        eye_centers_grid: List[Tuple[float, float]] = []
        if face_res is not None:
            for pt in (face_res.left_eye, face_res.right_eye):
                if pt is not None:
                    gx = (pt[0] - cx0) / max(1.0, cw) * (cols - 1)
                    gy = (pt[1] - cy0) / max(1.0, ch) * (rows - 1)
                    if -2 <= gx <= cols + 1 and -2 <= gy <= rows + 1:
                        eye_centers_grid.append((float(gy), float(gx)))

        if cfg.mode == "face" and face_res is not None:
            fx, fy, fw, fh = face_res.bbox
            scy = ((fy + fh * 0.45) - cy0) / max(1.0, ch)
            scx = ((fx + fw * 0.50) - cx0) / max(1.0, cw)
        elif cfg.mode == "body" and body_res is not None:
            scy = (body_res.center[1] - cy0) / max(1.0, ch)
            scx = (body_res.center[0] - cx0) / max(1.0, cw)
        else:
            scy, scx = 0.46, 0.50

        scy = float(np.clip(scy, 0.15, 0.85))
        scx = float(np.clip(scx, 0.15, 0.85))

        return AsciiFrameData(
            char_indices=char_indices,
            brightness=brightness,
            edge_map=grid_edge.astype(np.float32),
            subject_mask=grid_mask.astype(np.float32),
            eye_mask=grid_eye.astype(np.float32),
            eye_centers_grid=eye_centers_grid,
            subject_center_grid=(scy * (rows - 1), scx * (cols - 1)),
            source_aspect=source_aspect,
            palette_chars=palette_chars,
        )
