"""High-speed vectorized ASCII glyph renderer using Pillow + NumPy.

Pre-renders monospace characters into a cached glyph atlas once per palette &
cell size, then composites entire HD frames (1080x1920, 1920x1080, 1080x1080)
in milliseconds via pure NumPy broadcasting while strictly preserving the
original video's aspect ratio.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from animation_engine import AnimationFrameResult
from ascii_engine import AsciiFrameData
from effects import COLOR_THEMES, build_background_canvas, is_light_background

try:
    import cv2  # type: ignore

    _HAS_CV2 = True
except Exception:
    cv2 = None
    _HAS_CV2 = False


OUTPUT_PRESETS: Dict[str, Optional[Tuple[int, int]]] = {
    "1080 × 1920 (Vertical HD / Reels)": (1080, 1920),
    "1920 × 1080 (Landscape Full HD)": (1920, 1080),
    "1080 × 1080 (Square HD / Feed)": (1080, 1080),
    "1440 × 1440 (Square QHD Ultra)": (1440, 1440),
    "2160 × 3840 (4K Vertical / Reels)": (2160, 3840),
    "Original Aspect (Full HD 1920px)": None,
}


def resolve_output_size(
    preset_size: Optional[Tuple[int, int]],
    src_width: int,
    src_height: int,
    max_edge: int = 1920,
) -> Tuple[int, int]:
    """Resolve an output preset into even (width, height) pixel dimensions."""
    if preset_size is not None:
        return (int(preset_size[0]) & ~1, int(preset_size[1]) & ~1)
    sw = max(16, int(src_width))
    sh = max(16, int(src_height))
    scale = float(max_edge) / max(sw, sh)
    # Upscale small portraits cleanly to sharp HD, cap giant 8K photos cleanly
    ow = max(480, int(round(sw * scale))) & ~1
    oh = max(480, int(round(sh * scale))) & ~1
    return (ow, oh)

_FONT_CANDIDATES: List[str] = [
    r"C:\Windows\Fonts\CascadiaMono.ttf",
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\consolab.ttf",
    r"C:\Windows\Fonts\lucon.ttf",
    r"C:\Windows\Fonts\courbd.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
]


def _load_monospace_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_size = max(6, int(font_size))
    for path in _FONT_CANDIDATES:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, font_size)
            except Exception:
                continue
    return ImageFont.load_default()


class GlyphAtlas:
    """Cached Pillow bitmap atlas for fast vectorized ASCII frame rendering."""

    def __init__(self, palette_chars: str, cell_w: int, cell_h: int) -> None:
        self.palette_chars = palette_chars
        self.cell_w = max(3, int(cell_w))
        self.cell_h = max(5, int(cell_h))
        self.bitmaps = self._build_atlas()

    def _build_atlas(self) -> np.ndarray:
        n = len(self.palette_chars)
        atlas = np.zeros((n, self.cell_h, self.cell_w), dtype=np.float32)

        # Render glyphs at 2x supersampling then downsample with LANCZOS so thin ASCII
        # strokes (-, :, ., /, \, @) stay razor-sharp at 1080p, QHD, and 4K resolutions.
        ss = 2
        hi_w = self.cell_w * ss
        hi_h = self.cell_h * ss
        font_size = max(12, int(round(hi_h * 0.96)))
        font = _load_monospace_font(font_size)

        # Slightly shrink font if widest glyph '@' overflows cell width
        while font_size > 10:
            probe = font.getbbox("@")
            gw = probe[2] - probe[0]
            if gw <= hi_w * 1.08:
                break
            font_size -= 1
            font = _load_monospace_font(font_size)

        for i, ch in enumerate(self.palette_chars):
            if ch == " ":
                continue
            # Special full/partial block glyphs fill exact cell cleanly on any font
            if ch in ("█", "▓", "▒", "░"):
                fill_map = {"█": 1.0, "▓": 0.72, "▒": 0.45, "░": 0.22}
                pad_x = max(0, self.cell_w // 12)
                pad_y = max(0, self.cell_h // 12)
                atlas[i, pad_y : self.cell_h - pad_y, pad_x : self.cell_w - pad_x] = fill_map[ch]
                continue

            img = Image.new("L", (hi_w, hi_h), 0)
            draw = ImageDraw.Draw(img)
            bbox = draw.textbbox((0, 0), ch, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            tx = (hi_w - tw) / 2.0 - bbox[0]
            ty = (hi_h - th) / 2.0 - bbox[1]
            draw.text((tx, ty), ch, fill=255, font=font)
            img_ds = img.resize((self.cell_w, self.cell_h), Image.LANCZOS)
            arr = np.asarray(img_ds, dtype=np.float32) / 255.0
            # Crisp gamma boost keeps delicate facial glyphs razor-sharp on pure black
            atlas[i] = np.clip(np.power(arr, 0.80) * 1.12, 0.0, 1.0)

        return atlas


class AsciiRenderer:
    """Renders animated ASCII frames onto a pure black target canvas."""

    def __init__(self) -> None:
        self._atlas_cache: Dict[Tuple[str, int, int], GlyphAtlas] = {}
        self._hud_font_cache: Dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

    def _get_atlas(self, palette_chars: str, cell_w: int, cell_h: int) -> GlyphAtlas:
        key = (palette_chars, cell_w, cell_h)
        atlas = self._atlas_cache.get(key)
        if atlas is None:
            atlas = GlyphAtlas(palette_chars, cell_w, cell_h)
            # Cap cache size cleanly
            if len(self._atlas_cache) > 8:
                self._atlas_cache.clear()
            self._atlas_cache[key] = atlas
        return atlas

    def _get_hud_font(self, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        font = self._hud_font_cache.get(size)
        if font is None:
            font = _load_monospace_font(size)
            self._hud_font_cache[size] = font
        return font

    def render(
        self,
        ascii_frame: AsciiFrameData,
        anim_res: AnimationFrameResult,
        output_width: int,
        output_height: int,
        theme: str = "Monochrome Silver (White/Grey)",
        background_style: str = "Grey Studio (Black–Grey–White)",
        frame_idx: int = 0,
        total_frames: int = 1,
        fps: float = 30.0,
    ) -> np.ndarray:
        """Render one high-resolution RGB uint8 frame with B&W/grey studio compositing."""
        out_w = max(160, int(output_width))
        out_h = max(160, int(output_height))
        rows, cols = anim_res.char_indices.shape
        light_bg = is_light_background(background_style)

        # Compute exact fitted display rectangle preserving source aspect ratio
        src_aspect = max(0.2, min(5.0, float(ascii_frame.source_aspect)))
        pad_ratio = 0.89 if anim_res.hud_lines else 0.95
        max_w = out_w * pad_ratio
        max_h = out_h * pad_ratio

        if max_w / max_h > src_aspect:
            fit_h = max_h
            fit_w = fit_h * src_aspect
        else:
            fit_w = max_w
            fit_h = fit_w / src_aspect

        cell_w = max(3, int(round(fit_w / max(1, cols))))
        cell_h = max(5, int(round(fit_h / max(1, rows))))

        # Ensure grid never overflows output canvas
        while cell_w * cols > out_w and cell_w > 3:
            cell_w -= 1
        while cell_h * rows > out_h and cell_h > 4:
            cell_h -= 1

        grid_w = cell_w * cols
        grid_h = cell_h * rows

        atlas = self._get_atlas(ascii_frame.palette_chars, cell_w, cell_h)
        max_idx = len(ascii_frame.palette_chars) - 1
        idx = np.clip(anim_res.char_indices, 0, max_idx)

        # Build alpha mask + glyph color directly at 4D block resolution (zero-repeat!)
        bri = np.clip(anim_res.brightness, 0.0, 1.0)
        is_reel_bw = theme == "Reel Silver B&W (Reference)"
        core_rgb, _ = COLOR_THEMES.get(theme, COLOR_THEMES["Reel Silver B&W (Reference)"])
        # Auto-ensure legibility if user picks white glyphs on light paper background
        if light_bg and float(np.mean(core_rgb)) > 180.0:
            core_rgb = (18, 20, 24)
        core = np.array(core_rgb, dtype=np.float32) / 255.0

        glyph_4d = atlas.bitmaps[idx]  # (rows, cols, cell_h, cell_w)

        if is_reel_bw:
            # Proper crisp ASCII format in the warm silver-white / ash-grey / velvet-black
            # reference palette: EVERY character stays sharp and clearly readable, with just
            # a whisper of tonal backing so highlights glow smoothly like a B&W reel screen
            # while dark hair, eyebrows, lashes & pupils remain deep matte black.
            fg_mask = (bri > 0.015).astype(np.float32)
            toned = np.clip((bri - 0.08) / 0.86, 0.0, 1.0)
            toned = np.power(toned, 0.90)
            # Subtle tonal depth (0.14 max) keeps letters unmistakable instead of solid blocks
            base_plane = (toned * 0.14 * fg_mask).astype(np.float32)
            # Crisp full-contrast ASCII glyphs carry the entire portrait & shading
            stroke_strength = (0.28 + 0.72 * toned) * fg_mask
            alpha_4d = np.clip(
                base_plane[:, :, None, None] + glyph_4d * stroke_strength[:, :, None, None],
                0.0,
                1.0,
            )
            alpha_4d *= np.clip((bri - 0.015) / 0.08, 0.0, 1.0)[:, :, None, None]
        else:
            cell_alpha = ((0.18 + 0.82 * bri) * (bri > 0.008)).astype(np.float32)
            alpha_4d = glyph_4d * cell_alpha[:, :, None, None]

        if anim_res.rgb_tint is not None and not light_bg:
            cell_rgb = np.clip(core[None, None, :] * anim_res.rgb_tint, 0.0, 1.0).astype(np.float32)
            fg_4d = alpha_4d[..., None] * cell_rgb[:, :, None, None, :]
            fg_grid = fg_4d.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3)
        else:
            alpha_grid = alpha_4d.transpose(0, 2, 1, 3).reshape(grid_h, grid_w)
            fg_grid = alpha_grid[..., None] * core[None, None, :]

        alpha_grid = alpha_4d.transpose(0, 2, 1, 3).reshape(grid_h, grid_w)

        # Apply smooth Cinematic Zoom / Eye-Tracking focus zoom inside the fitted grid
        if anim_res.zoom_factor > 1.005:
            z = float(np.clip(anim_res.zoom_factor, 1.0, 2.5))
            cy_n, cx_n = anim_res.zoom_center
            crop_w = max(32, int(round(grid_w / z)))
            crop_h = max(32, int(round(grid_h / z)))
            cx = int(round(cx_n * grid_w))
            cy = int(round(cy_n * grid_h))
            x0 = int(np.clip(cx - crop_w // 2, 0, max(0, grid_w - crop_w)))
            y0 = int(np.clip(cy - crop_h // 2, 0, max(0, grid_h - crop_h)))
            sub_fg = fg_grid[y0 : y0 + crop_h, x0 : x0 + crop_w]
            sub_a = alpha_grid[y0 : y0 + crop_h, x0 : x0 + crop_w]
            if _HAS_CV2:
                fg_grid = cv2.resize(sub_fg, (grid_w, grid_h), interpolation=cv2.INTER_LINEAR)
                alpha_grid = cv2.resize(sub_a, (grid_w, grid_h), interpolation=cv2.INTER_LINEAR)
            else:
                pil_sub = Image.fromarray(np.clip(sub_fg * 255.0, 0, 255).astype(np.uint8))
                fg_grid = np.asarray(pil_sub.resize((grid_w, grid_h), Image.BILINEAR), dtype=np.float32) / 255.0
                pil_a = Image.fromarray(np.clip(sub_a * 255.0, 0, 255).astype(np.uint8), mode="L")
                alpha_grid = np.asarray(pil_a.resize((grid_w, grid_h), Image.BILINEAR), dtype=np.float32) / 255.0

        # Composite cleanly onto cached monochrome black/white/grey background!
        canvas = build_background_canvas(background_style, out_h, out_w).copy()
        ox = max(0, (out_w - grid_w) // 2)
        oy = max(0, (out_h - grid_h) // 2)
        blit_w = min(grid_w, out_w - ox)
        blit_h = min(grid_h, out_h - oy)
        a_slice = np.clip(alpha_grid[:blit_h, :blit_w], 0.0, 1.0)[..., None]
        # Premultiplied-style crisp alpha composite over black/grey/white studio gradient
        if anim_res.rgb_tint is not None and not light_bg:
            canvas[oy : oy + blit_h, ox : ox + blit_w] = np.clip(
                canvas[oy : oy + blit_h, ox : ox + blit_w] * (1.0 - a_slice * 0.92) + fg_grid[:blit_h, :blit_w],
                0.0,
                1.0,
            )
        else:
            canvas[oy : oy + blit_h, ox : ox + blit_w] = np.clip(
                canvas[oy : oy + blit_h, ox : ox + blit_w] * (1.0 - a_slice)
                + core[None, None, :] * a_slice,
                0.0,
                1.0,
            )

        # Draw crisp glowing horizontal scan beam overlay when in Scanning Effect mode
        if anim_res.scan_row is not None:
            beam_y = int(round(oy + (anim_res.scan_row / max(1.0, rows - 1)) * blit_h))
            if 0 <= beam_y < out_h:
                band = max(2, int(out_h * 0.0035))
                y_start = max(0, beam_y - band)
                y_end = min(out_h, beam_y + band + 1)
                if light_bg:
                    canvas[y_start:y_end, ox : ox + blit_w] *= 0.65
                    canvas[beam_y : min(out_h, beam_y + 2), ox : ox + blit_w] = 0.08
                else:
                    beam_col = np.clip(core * 1.3 + 0.35, 0.0, 1.0)
                    canvas[y_start:y_end, ox : ox + blit_w] = np.clip(
                        canvas[y_start:y_end, ox : ox + blit_w] + beam_col * 0.40, 0.0, 1.0
                    )
                    canvas[beam_y : min(out_h, beam_y + 2), ox : ox + blit_w] = np.clip(
                        canvas[beam_y : min(out_h, beam_y + 2), ox : ox + blit_w] + 0.62, 0.0, 1.0
                    )

        # Convert to uint8 for crisp Pillow vector overlays (eye reticle & terminal HUD)
        canvas_u8 = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
        if not anim_res.eye_overlays and not anim_res.hud_lines:
            return canvas_u8

        pil = Image.fromarray(canvas_u8, mode="RGB")
        draw = ImageDraw.Draw(pil)
        cr, cg, cb = core_rgb
        line_w = max(1, out_w // 420)

        # Optional Eye Tracking targeting brackets
        if anim_res.eye_overlays:
            for ny, nx, rad_n in anim_res.eye_overlays:
                px = ox + nx * blit_w
                py = oy + ny * blit_h
                rad = max(12, int(rad_n * min(blit_w, blit_h)))
                if anim_res.zoom_factor > 1.005:
                    z = anim_res.zoom_factor
                    zcy = oy + anim_res.zoom_center[0] * blit_h
                    zcx = ox + anim_res.zoom_center[1] * blit_w
                    px = zcx + (px - zcx) * z
                    py = zcy + (py - zcy) * z
                    rad = int(rad * z)

                x0, y0 = int(px - rad), int(py - rad * 0.72)
                x1, y1 = int(px + rad), int(py + rad * 0.72)
                arm = max(5, rad // 3)
                col = (
                    (max(0, cr - 10), max(0, cg - 10), max(0, cb - 10))
                    if light_bg
                    else (min(255, cr + 25), min(255, cg + 25), min(255, cb + 25))
                )
                draw.line([(x0, y0 + arm), (x0, y0), (x0 + arm, y0)], fill=col, width=line_w)
                draw.line([(x1 - arm, y0), (x1, y0), (x1, y0 + arm)], fill=col, width=line_w)
                draw.line([(x0, y1 - arm), (x0, y1), (x0 + arm, y1)], fill=col, width=line_w)
                draw.line([(x1 - arm, y1), (x1, y1), (x1, y1 - arm)], fill=col, width=line_w)
                tk = max(3, rad // 7)
                draw.line([(px - tk, py), (px + tk, py)], fill=col, width=1)
                draw.line([(px, py - tk), (px, py + tk)], fill=col, width=1)

        # Optional minimalist retro terminal HUD metadata
        if anim_res.hud_lines:
            hud_size = max(13, int(out_w * 0.017))
            hud_font = self._get_hud_font(hud_size)
            pad_x = max(18, int(out_w * 0.035))
            pad_y = max(18, int(out_h * 0.028))
            dim_col = (40, 44, 50) if light_bg else (min(255, int(cr * 0.85 + 22)), min(255, int(cg * 0.85 + 22)), min(255, int(cb * 0.85 + 22)))
            for idx_line, line in enumerate(anim_res.hud_lines[:2]):
                draw.text((pad_x, pad_y + idx_line * (hud_size + 5)), line, fill=dim_col, font=hud_font)

            t_sec = frame_idx / max(1.0, fps)
            mins = int(t_sec // 60)
            secs = t_sec % 60
            rec_label = f"REC  {mins:02d}:{secs:04.1f}"
            bbox = draw.textbbox((0, 0), rec_label, font=hud_font)
            tw = bbox[2] - bbox[0]
            rx = out_w - pad_x - tw
            draw.text((rx, pad_y), rec_label, fill=dim_col, font=hud_font)
            if (int(t_sec * 2.0) % 2) == 0:
                dot_r = max(3, hud_size // 4)
                dx = rx - dot_r * 3
                dy = pad_y + hud_size // 2
                draw.ellipse([dx - dot_r, dy - dot_r, dx + dot_r, dy + dot_r], fill=(220, 52, 52))

        return np.asarray(pil, dtype=np.uint8)
