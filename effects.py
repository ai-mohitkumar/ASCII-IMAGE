"""Post-processing cinematic CRT and retro LED visual effects.

Provides vectorized NumPy/OpenCV implementations for:
- Color themes (Phosphor White, Matrix Green, Retro Amber, Cyber Cyan, Monochrome)
- RGB phosphor glow & halation
- Chromatic aberration / RGB channel split
- Horizontal CRT scanlines
- Subtle vignette & monitor bezel feel
- Controlled digital noise and flicker
- Glitch horizontal slice displacement
- Optional anamorphic cinematic letterbox borders
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

try:
    import cv2  # type: ignore

    _HAS_CV2 = True
except Exception:
    cv2 = None
    _HAS_CV2 = False

try:
    from scipy.ndimage import gaussian_filter  # type: ignore

    _HAS_SCIPY = True
except Exception:
    gaussian_filter = None
    _HAS_SCIPY = False


# Theme name -> (core RGB uint8, halo/glow RGB uint8)
COLOR_THEMES: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
    "Reel Silver B&W (Reference)": ((238, 236, 230), (140, 138, 134)),
    "Monochrome Silver (White/Grey)": ((246, 247, 249), (156, 162, 170)),
    "Charcoal Ink (Black on Light)": ((16, 18, 22), (82, 86, 94)),
    "Pure Monochrome": ((255, 255, 255), (195, 198, 202)),
    "Phosphor White": ((238, 245, 255), (125, 165, 225)),
    "Matrix Green": ((44, 255, 122), (0, 210, 82)),
    "Retro Amber": ((255, 186, 46), (255, 108, 0)),
    "Cyber Cyan": ((52, 238, 255), (0, 148, 255)),
}

BACKGROUND_STYLES: Dict[str, str] = {
    "Deep Reel Black (#060606)": "reel_black",
    "Pure White (#FFFFFF)": "pure_white",
    "Grey Studio (Black–Grey–White)": "grey_studio",
    "Soft Light Grey & White": "light_grey",
    "High-Contrast Split Grey": "split_grey",
    "Graphite Charcoal": "graphite",
    "Classic Pure Black": "pure_black",
}

LIGHT_BACKGROUNDS = {"light_grey", "pure_white", "Light Grey & White"}

_BG_CACHE: Dict[Tuple[str, int, int], np.ndarray] = {}


def is_light_background(bg_style: str) -> bool:
    """Return True if the chosen background style requires dark ink glyphs."""
    key = BACKGROUND_STYLES.get(bg_style, bg_style)
    return key in ("light_grey", "pure_white")


def build_background_canvas(bg_style: str, height: int, width: int) -> np.ndarray:
    """Build and cache a smooth float32 [0, 1] monochrome black/white/grey background."""
    key_name = BACKGROUND_STYLES.get(bg_style, bg_style)
    cache_key = (key_name, height, width)
    cached = _BG_CACHE.get(cache_key)
    if cached is not None:
        return cached

    yy = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]

    if key_name == "pure_black":
        bg_rgb = np.zeros((height, width, 3), dtype=np.float32)
    elif key_name == "pure_white":
        bg_rgb = np.ones((height, width, 3), dtype=np.float32)
    elif key_name == "reel_black":
        # Rich matte dark screen matching the reference reel (warm deep black #050505–#121211)
        r2 = (xx * xx) * 0.85 + (yy * yy) * 0.80
        g = np.clip(0.055 - 0.038 * r2, 0.015, 0.065)
        bg_rgb = np.stack([g * 1.00, g * 0.99, g * 0.96], axis=2).astype(np.float32)
    elif key_name == "graphite":
        # Smooth matte dark grey center to rich black border
        r2 = (xx * xx) * 0.90 + (yy * yy) * 0.85
        bg_gray = np.clip(0.18 - 0.12 * r2, 0.04, 0.22)
        bg_rgb = np.repeat(bg_gray[..., None], 3, axis=2).astype(np.float32)
    elif key_name == "light_grey":
        # Editorial gallery white/silver center gently shading to neutral grey edges
        r2 = (xx * xx) * 0.80 + (yy * yy) * 0.72
        bg_gray = np.clip(0.95 - 0.22 * r2, 0.66, 0.96)
        bg_rgb = np.repeat(bg_gray[..., None], 3, axis=2).astype(np.float32)
    elif key_name == "split_grey":
        # Sleek diagonal black → mid-grey → soft white studio sweep
        diag = np.clip((xx * 0.55 - yy * 0.45) * 0.5 + 0.5, 0.0, 1.0)
        bg_gray = np.clip(0.06 + 0.52 * (diag ** 1.35), 0.05, 0.62)
        bg_rgb = np.repeat(bg_gray[..., None], 3, axis=2).astype(np.float32)
    else:
        # "grey_studio": rich black corners, balanced slate-grey midtones, soft light-grey halo.
        r2 = (xx * xx) * 0.88 + (yy * yy) * 0.78
        radial = np.exp(-r2 * 1.45)
        diag = (xx * 0.35 - yy * 0.25) * 0.5 + 0.5
        bg_gray = np.clip(0.07 + 0.34 * radial + 0.12 * diag, 0.05, 0.56)
        bg_rgb = np.repeat(bg_gray[..., None], 3, axis=2).astype(np.float32)

    if len(_BG_CACHE) > 8:
        _BG_CACHE.clear()
    _BG_CACHE[cache_key] = bg_rgb
    return bg_rgb


@dataclass
class EffectsConfig:
    """Visual post-processing configuration."""

    theme: str = "Reel Silver B&W (Reference)"
    background_style: str = "Deep Reel Black (#060606)"
    crt_mode: bool = True
    scanlines: float = 0.34  # Crisp horizontal CRT scanlines matching the reference reel
    rgb_glow: float = 0.20  # Soft warm silver screen bloom
    digital_noise: float = 0.025  # 0.0 - 0.5
    flicker: float = 0.02  # 0.0 - 0.4
    letterbox: bool = False
    vignette: float = 0.26  # 0.0 - 1.0
    chromatic_aberration: float = 0.0  # pixels


def _fast_bloom(img_f: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    """Compute soft CRT phosphor halation bloom efficiently via downsample-blur-upsample."""
    h, w = img_f.shape[:2]
    ds = 4 if max(h, w) > 960 else 6
    sh = max(8, h // ds)
    sw = max(8, w // ds)
    s_sigma = max(0.8, sigma / ds)

    if _HAS_CV2:
        small = cv2.resize(img_f, (sw, sh), interpolation=cv2.INTER_AREA)
        k = max(3, int(round(s_sigma * 4)) | 1)
        blurred = cv2.GaussianBlur(small, (k, k), sigmaX=s_sigma)
        return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)

    if _HAS_SCIPY:
        from PIL import Image

        small = np.asarray(
            Image.fromarray(np.clip(img_f * 255.0, 0, 255).astype(np.uint8)).resize((sw, sh), Image.BOX),
            dtype=np.float32,
        ) / 255.0
        blurred = np.empty_like(small)
        for ch in range(3):
            blurred[..., ch] = gaussian_filter(small[..., ch], sigma=s_sigma)
        return np.asarray(
            Image.fromarray(np.clip(blurred * 255.0, 0, 255).astype(np.uint8)).resize((w, h), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0

    # Minimal fallback if neither cv2 nor scipy is installed
    return img_f


class VisualEffectsProcessor:
    """Applies cached, vectorized CRT/LED cinematic effects to rendered ASCII frames."""

    def __init__(self, config: EffectsConfig | None = None) -> None:
        self.config = config or EffectsConfig()
        self._scanline_cache: Dict[Tuple[int, float], np.ndarray] = {}
        self._vignette_cache: Dict[Tuple[int, int, float], np.ndarray] = {}
        self._grain_cache: Dict[Tuple[int, int, float], List[np.ndarray]] = {}

    def _get_grain(self, h: int, w: int, noise_s: float, frame_idx: int) -> np.ndarray:
        """Return a fast cached analog film-grain slice (8-frame cyclic bank)."""
        key = (h, w, round(noise_s, 3))
        bank = self._grain_cache.get(key)
        if bank is None:
            rng = np.random.default_rng(1337)
            nh = max(16, h // 2)
            nw = max(16, w // 2)
            bank = []
            for _ in range(8):
                g = rng.normal(0.0, noise_s * 0.20, size=(nh, nw)).astype(np.float32)
                if _HAS_CV2:
                    g = cv2.resize(g, (w, h), interpolation=cv2.INTER_NEAREST)
                else:
                    g = np.repeat(np.repeat(g, 2, axis=0), 2, axis=1)[:h, :w]
                bank.append(g[..., None])
            if len(self._grain_cache) > 4:
                self._grain_cache.clear()
            self._grain_cache[key] = bank
        return bank[frame_idx % len(bank)]

    def _get_scanline_mask(self, h: int, strength: float) -> np.ndarray:
        key = (h, round(strength, 3))
        cached = self._scanline_cache.get(key)
        if cached is not None:
            return cached
        ys = np.arange(h, dtype=np.float32)
        # Authentic CRT shadow-mask cadence every 3 pixels (or 2 on smaller previews)
        period = 3.0 if h >= 720 else 2.0
        wave = 0.5 + 0.5 * np.cos(ys * (2.0 * np.pi / period))
        mask = (1.0 - strength * 0.62 * wave).astype(np.float32)[:, None, None]
        self._scanline_cache[key] = mask
        return mask

    def _get_vignette_mask(self, h: int, w: int, strength: float) -> np.ndarray:
        key = (h, w, round(strength, 3))
        cached = self._vignette_cache.get(key)
        if cached is not None:
            return cached
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        # Slightly squircle-shaped CRT tube vignette
        r2 = (xx ** 2) * 0.92 + (yy ** 2) * 0.96 + (xx ** 2) * (yy ** 2) * 0.45
        mask = np.clip(1.0 - strength * 0.55 * (r2 ** 1.35), 0.18, 1.0).astype(np.float32)[..., None]
        self._vignette_cache[key] = mask
        return mask

    def apply(
        self,
        rgb_frame: np.ndarray,
        frame_idx: int = 0,
        glitch_slices: List[Tuple[float, float, int]] | None = None,
        rgb_split_px: float = 0.0,
        flicker_gain: float = 1.0,
    ) -> np.ndarray:
        """Apply CRT effects, glow, scanlines, noise, flicker, and letterbox borders."""
        cfg = self.config
        h, w = rgb_frame.shape[:2]
        out = rgb_frame.astype(np.float32)
        out *= (1.0 / 255.0)

        # 1) Glitch horizontal slice shifts
        if glitch_slices:
            for y0_n, y1_n, px_shift in glitch_slices:
                y0 = max(0, min(h - 1, int(y0_n * h)))
                y1 = max(y0 + 1, min(h, int(y1_n * h)))
                if px_shift != 0:
                    out[y0:y1] = np.roll(out[y0:y1], int(px_shift), axis=1)

        # 2) Subtle RGB glow / phosphor halation (dark-mode backgrounds only; preserves light paper clarity!)
        glow_strength = float(np.clip(cfg.rgb_glow, 0.0, 1.0))
        light_bg = is_light_background(cfg.background_style)
        if (not light_bg) and glow_strength > 0.02:
            if max(h, w) > 960:
                tight = _fast_bloom(out, sigma=max(2.0, min(h, w) * 0.0045))
                wide = _fast_bloom(out, sigma=max(5.5, min(h, w) * 0.017))
                halo_raw = tight * 0.60 + wide * 0.40
            else:
                halo_raw = _fast_bloom(out, sigma=max(3.5, min(h, w) * 0.012))
            _, glow_rgb = COLOR_THEMES.get(cfg.theme, COLOR_THEMES["Monochrome Silver (White/Grey)"])
            tint = np.array(glow_rgb, dtype=np.float32)[None, None, :] / 255.0
            halo = halo_raw * (0.50 + 0.50 * tint)
            core_luma = np.max(out, axis=2, keepdims=True)
            halo_weight = (1.0 - core_luma * 0.48) * glow_strength * 0.72
            out += halo * halo_weight
            np.clip(out, 0.0, 1.0, out=out)

        # 3) Chromatic aberration / RGB channel split (skip on pure monochrome silver/ink unless glitching)
        is_mono_theme = cfg.theme in (
            "Reel Silver B&W (Reference)",
            "Monochrome Silver (White/Grey)",
            "Charcoal Ink (Black on Light)",
            "Pure Monochrome",
        )
        base_ab = 0.0 if (is_mono_theme or light_bg) else float(cfg.chromatic_aberration)
        split = max(float(rgb_split_px), base_ab if cfg.crt_mode else 0.0)
        shift = int(round(split * (w / 1080.0)))
        if shift >= 1:
            r_ch = np.roll(out[..., 0], shift, axis=1)
            b_ch = np.roll(out[..., 2], -shift, axis=1)
            mix = 0.38 if rgb_split_px <= base_ab + 0.5 else 0.72
            out[..., 0] = out[..., 0] * (1.0 - mix) + r_ch * mix
            out[..., 2] = out[..., 2] * (1.0 - mix) + b_ch * mix

        # 4) Crisp horizontal CRT scanlines (gives the iconic reference reel screen texture!)
        scan_s = float(np.clip(cfg.scanlines, 0.0, 1.0)) * (0.35 if light_bg else 1.0)
        if cfg.crt_mode and scan_s > 0.01:
            if cfg.theme == "Reel Silver B&W (Reference)":
                # Slightly tighter scanline pitch for rich shaded silver-grey horizontal banding
                ys = np.arange(h, dtype=np.float32)
                period = 3.0 if h >= 900 else 2.0
                sl_wave = 0.5 + 0.5 * np.cos(ys * (2.0 * np.pi / period))
                sl_mask = (1.0 - scan_s * 0.72 * sl_wave).astype(np.float32)[:, None, None]
                out *= sl_mask
            else:
                out *= self._get_scanline_mask(h, scan_s)

        # 5) CRT subtle vignette
        vig_s = float(np.clip(cfg.vignette, 0.0, 1.0)) * (0.45 if light_bg else 1.0)
        if cfg.crt_mode and vig_s > 0.01:
            out *= self._get_vignette_mask(h, w, vig_s)

        # 6) Controlled cached digital noise (subtle film/CRT phosphor grain)
        noise_s = float(np.clip(cfg.digital_noise, 0.0, 0.5))
        if noise_s > 0.005:
            out += self._get_grain(h, w, noise_s, frame_idx)
            np.clip(out, 0.0, 1.0, out=out)

        # 7) Subtle power/phosphor flicker
        total_flicker = float(flicker_gain)
        if cfg.flicker > 0.002:
            total_flicker *= 1.0 + float(cfg.flicker) * 0.22 * np.sin(frame_idx * 1.9 + 0.7)
        if abs(total_flicker - 1.0) > 0.001:
            out = np.clip(out * total_flicker, 0.0, 1.0)

        # 8) Optional cinematic anamorphic letterbox matte bars
        if cfg.letterbox:
            # 2.35:1 cinematic framing inside landscape/square, or subtle top/bottom matte in vertical
            if w >= h:
                target_h = int(w / 2.35)
                bar_h = max(0, (h - target_h) // 2)
            else:
                bar_h = int(h * 0.085)
            if bar_h > 0:
                out[:bar_h, :, :] = 0.0
                out[h - bar_h :, :, :] = 0.0
                # Crisp subtle hairline border on letterbox edges
                out[bar_h : min(h, bar_h + 1), :, :] *= 0.45
                out[max(0, h - bar_h - 1) : h - bar_h, :, :] *= 0.45

        return np.clip(out * 255.0, 0, 255).astype(np.uint8)
