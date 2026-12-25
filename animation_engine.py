"""Animation modes and smooth transitions for ASCII Motion Studio.

Implements all 8 requested animation styles deterministically so playback is
silky-smooth across 24, 30, and 60 FPS with zero unintended character flicker
unless Glitch Mode or Terminal flicker is explicitly active.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ascii_engine import AsciiFrameData

ANIMATION_MODES: List[str] = [
    "Random Character Reveal",
    "Matrix Reveal",
    "Scanning Effect",
    "Glitch Effect",
    "Eye Tracking Effect",
    "Cinematic Zoom",
    "Terminal Animation",
    "Wave Distortion",
]


@dataclass
class AnimationConfig:
    """Configuration for ASCII animation mode and optional smooth transition."""

    mode: str = "Matrix Reveal"
    secondary_mode: Optional[str] = None
    transition_start: float = 0.52  # normalized progress in [0, 1]
    transition_duration: float = 0.24
    intensity: float = 0.78  # 0.0 to 1.0
    seed: int = 42
    show_eye_reticle: bool = True
    show_terminal_hud: bool = True


@dataclass
class AnimationFrameResult:
    """Animated ASCII frame ready for high-resolution glyph rendering."""

    char_indices: np.ndarray  # int32 (rows, cols)
    brightness: np.ndarray  # float32 (rows, cols) in [0, 1]
    rgb_tint: Optional[np.ndarray] = None  # float32 (rows, cols, 3) optional RGB override/multiplier
    scan_row: Optional[float] = None  # row index for glowing scanline beam
    zoom_factor: float = 1.0
    zoom_center: Tuple[float, float] = (0.45, 0.50)  # normalized (cy, cx)
    glitch_slices: List[Tuple[float, float, int]] = field(default_factory=list)  # (norm_y0, norm_y1, px_shift)
    rgb_split_px: float = 0.0
    flicker_gain: float = 1.0
    eye_overlays: List[Tuple[float, float, float]] = field(default_factory=list)  # (norm_y, norm_x, radius_norm)
    hud_lines: List[str] = field(default_factory=list)


def _ease_in_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 4 * x * x * x if x < 0.5 else 1 - pow(-2 * x + 2, 3) / 2


def _ease_out_quart(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1 - pow(1 - x, 4)


def _cosine_blend(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 0.5 - 0.5 * math.cos(math.pi * x)


class AnimationEngine:
    """Applies deterministic frame-by-frame ASCII animations and smooth transitions."""

    def __init__(self, config: Optional[AnimationConfig] = None) -> None:
        self.config = config or AnimationConfig()
        self._cache: Dict[Tuple[int, int, int], Dict[str, np.ndarray]] = {}

    def _get_grid_seeds(self, rows: int, cols: int) -> Dict[str, np.ndarray]:
        key = (rows, cols, self.config.seed)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        rng = np.random.default_rng(self.config.seed)
        reveal_order = rng.random((rows, cols), dtype=np.float32)
        # Bias foreground reveal slightly faster near the center so the face forms organically
        ys = (np.linspace(-1.0, 1.0, rows, dtype=np.float32)[:, None]) ** 2
        xs = (np.linspace(-1.0, 1.0, cols, dtype=np.float32)[None, :]) ** 2
        radial = np.sqrt(ys + xs) / math.sqrt(2.0)
        reveal_biased = np.clip(reveal_order * 0.72 + radial * 0.28, 0.0, 1.0)

        col_speed = rng.uniform(0.72, 1.55, size=(cols,)).astype(np.float32)
        col_delay = rng.uniform(0.0, 0.34, size=(cols,)).astype(np.float32)
        col_tail = rng.uniform(5.0, max(9.0, rows * 0.36), size=(cols,)).astype(np.float32)
        glyph_phase = rng.integers(0, 997, size=(rows, cols), dtype=np.int32)
        terminal_phase = rng.uniform(0.0, math.tau, size=(rows, cols)).astype(np.float32)
        terminal_mask = rng.random((rows, cols), dtype=np.float32)

        data = {
            "reveal": reveal_biased,
            "col_speed": col_speed,
            "col_delay": col_delay,
            "col_tail": col_tail,
            "glyph_phase": glyph_phase,
            "terminal_phase": terminal_phase,
            "terminal_mask": terminal_mask,
        }
        self._cache[key] = data
        return data

    def _run_mode(
        self,
        mode: str,
        frame: AsciiFrameData,
        frame_idx: int,
        total_frames: int,
        fps: float,
    ) -> AnimationFrameResult:
        rows, cols = frame.char_indices.shape
        n_chars = len(frame.palette_chars)
        progress = float(frame_idx) / max(1.0, float(total_frames - 1))
        t_sec = float(frame_idx) / max(1.0, float(fps))
        intensity = float(np.clip(self.config.intensity, 0.0, 1.0))
        seeds = self._get_grid_seeds(rows, cols)

        base_idx = frame.char_indices.copy()
        base_bri = frame.brightness.copy()
        scy_norm = frame.subject_center_grid[0] / max(1.0, rows - 1)
        scx_norm = frame.subject_center_grid[1] / max(1.0, cols - 1)

        if mode == "Random Character Reveal":
            # Progressive deterministic scramble-to-lock reveal
            reveal_p = _ease_out_quart(min(1.0, progress / 0.72))
            reveal_map = seeds["reveal"]
            revealed = reveal_map <= reveal_p
            emerging = (reveal_map > reveal_p) & (reveal_map <= reveal_p + 0.10)

            out_idx = np.zeros_like(base_idx)
            out_bri = np.zeros_like(base_bri)

            out_idx[revealed] = base_idx[revealed]
            # Freshly locked chars briefly pop brighter before settling
            fresh_boost = np.clip(1.0 - (reveal_p - reveal_map) / 0.10, 0.0, 1.0) * revealed
            out_bri[revealed] = np.clip(base_bri[revealed] + fresh_boost[revealed] * 0.45 * intensity, 0.0, 1.0)

            # Emerging characters cycle briefly through symbols before snapping into place
            scramble = (seeds["glyph_phase"] + frame_idx * 3) % max(2, n_chars - 1) + 1
            active_emerge = emerging & (base_idx > 0)
            out_idx[active_emerge] = scramble[active_emerge]
            out_bri[active_emerge] = np.clip(base_bri[active_emerge] * 0.75 + 0.25, 0.0, 1.0)

            # Gentle ambient sparkle on faint random chars during intro
            spark = emerging & (base_idx == 0) & ((seeds["glyph_phase"] + frame_idx) % 19 == 0)
            out_idx[spark] = scramble[spark]
            out_bri[spark] = 0.24 * intensity

            return AnimationFrameResult(
                char_indices=out_idx,
                brightness=out_bri,
                zoom_center=(scy_norm, scx_norm),
                hud_lines=[f"REVEAL // {int(reveal_p * 100):03d}%"] if self.config.show_terminal_hud else [],
            )

        if mode == "Matrix Reveal":
            # Digital rain columns descend with bright white heads, locking in the real ASCII portrait
            row_grid = np.arange(rows, dtype=np.float32)[:, None]
            # Progress curve reaches well past bottom so all columns settle cleanly
            head_y = ((progress * 1.48 - seeds["col_delay"][None, :]) * seeds["col_speed"][None, :]) * rows
            dist_behind = head_y - row_grid  # >0 means rain head has passed this cell

            out_idx = np.zeros_like(base_idx)
            out_bri = np.zeros_like(base_bri)
            rgb_tint = np.ones((rows, cols, 3), dtype=np.float32)

            tail_len = seeds["col_tail"][None, :]
            in_tail = (dist_behind >= 0.0) & (dist_behind <= tail_len)
            is_head = (dist_behind >= 0.0) & (dist_behind < 1.8)
            locked = dist_behind > tail_len * 0.55

            # Rain glyphs change softly as the stream falls
            stream_idx = ((seeds["glyph_phase"] + (frame_idx // 2) * 7 + row_grid.astype(np.int32) * 3) % max(2, n_chars - 1)) + 1

            # Locked portrait characters stay crisp and rock-steady (zero flicker!)
            out_idx[locked] = base_idx[locked]
            out_bri[locked] = base_bri[locked]

            # Falling tail shimmer (brighter over foreground subject, faint in background)
            tail_fade = np.clip(1.0 - dist_behind / np.maximum(tail_len, 1.0), 0.0, 1.0)
            tail_vis = in_tail & (~locked)
            fg_boost = 0.22 + 0.78 * frame.subject_mask
            out_idx[tail_vis] = stream_idx[tail_vis]
            out_bri[tail_vis] = np.clip(tail_fade[tail_vis] * (0.55 + 0.45 * intensity) * fg_boost[tail_vis], 0.0, 1.0)

            # While tail passes over portrait chars, morph smoothly into the real glyph
            morph = in_tail & (dist_behind > tail_len * 0.22) & (base_idx > 0)
            out_idx[morph] = base_idx[morph]
            out_bri[morph] = np.clip(np.maximum(base_bri[morph], tail_fade[morph] * 0.85 * intensity), 0.0, 1.0)

            # Crisp glowing white-hot leading head droplet
            head_vis = is_head & (head_y >= 0.0) & (head_y < rows + 1.0)
            out_idx[head_vis] = stream_idx[head_vis]
            out_bri[head_vis] = np.clip(0.88 * fg_boost[head_vis] + 0.12, 0.0, 1.0)
            rgb_tint[head_vis] = np.array([1.75, 1.75, 1.75], dtype=np.float32)

            return AnimationFrameResult(
                char_indices=out_idx,
                brightness=out_bri,
                rgb_tint=rgb_tint,
                zoom_center=(scy_norm, scx_norm),
                hud_lines=[f"MATRIX STREAM // LOCK {int(min(100, progress * 128)):03d}%"] if self.config.show_terminal_hud else [],
            )

        if mode == "Scanning Effect":
            # Horizontal laser scan sweeps down revealing the portrait line by line with phosphor trail
            row_grid = np.arange(rows, dtype=np.float32)[:, None]
            if progress < 0.78:
                scan_y = _ease_in_out_cubic(progress / 0.78) * (rows - 1)
                revealed = np.broadcast_to(row_grid <= scan_y, (rows, cols))
                trail = np.broadcast_to(
                    np.exp(-np.maximum(0.0, scan_y - row_grid) / max(3.5, rows * 0.11)),
                    (rows, cols),
                ) * revealed
            else:
                # Hold crisp portrait while a gentle secondary verification sweep pulses
                sub_p = (progress - 0.78) / 0.22
                scan_y = sub_p * (rows - 1)
                revealed = np.ones((rows, cols), dtype=np.bool_)
                trail = np.broadcast_to(
                    np.exp(-np.abs(row_grid - scan_y) / max(2.5, rows * 0.07)) * 0.55,
                    (rows, cols),
                )

            out_idx = np.zeros_like(base_idx)
            out_bri = np.zeros_like(base_bri)
            rgb_tint = np.ones((rows, cols, 3), dtype=np.float32)

            out_idx[revealed] = base_idx[revealed]
            out_bri[revealed] = np.clip(base_bri[revealed] + trail[revealed] * 0.50 * intensity, 0.0, 1.0)

            # Ahead of the beam: faint sonar grid wireframe hints over subject contour
            ahead = ~revealed
            even_rows = np.broadcast_to((row_grid.astype(np.int32) % 2) == 0, (rows, cols))
            hint = ahead & (frame.edge_map > 0.35) & even_rows
            out_idx[hint] = min(2, n_chars - 1)
            out_bri[hint] = 0.16 * intensity

            # Beam band highlights pure white-ish phosphor core
            on_beam = np.broadcast_to(np.abs(row_grid - scan_y) < 1.35, (rows, cols))
            rgb_tint[on_beam & (out_idx > 0)] = np.array([1.6, 1.6, 1.6], dtype=np.float32)

            return AnimationFrameResult(
                char_indices=out_idx,
                brightness=out_bri,
                rgb_tint=rgb_tint,
                scan_row=float(scan_y),
                zoom_center=(scy_norm, scx_norm),
                hud_lines=[f"BIOMETRIC SCAN // Y:{int(scan_y):03d}/{rows:03d}"] if self.config.show_terminal_hud else [],
            )

        if mode == "Glitch Effect":
            # Rhythmic controlled digital glitch bursts — crisp portrait between spikes!
            rng = np.random.default_rng(self.config.seed + frame_idx * 31)
            # Trigger glitch spikes periodically (about 35% of frames have noticeable bursts)
            wave = math.sin(t_sec * 5.2) + 0.65 * math.sin(t_sec * 13.7 + 1.2)
            burst_strength = max(0.0, (wave - 0.18) / 1.47) * intensity
            if rng.random() < 0.14 * intensity:
                burst_strength = max(burst_strength, 0.85 * intensity)

            out_idx = base_idx.copy()
            out_bri = base_bri.copy()
            slices: List[Tuple[float, float, int]] = []
            rgb_split = 1.5 + 8.5 * burst_strength

            if burst_strength > 0.08:
                n_slices = int(rng.integers(2, 7))
                for _ in range(n_slices):
                    r0 = int(rng.integers(0, max(1, rows - 2)))
                    rh = int(rng.integers(1, max(2, int(rows * 0.09))))
                    r1 = min(rows, r0 + rh)
                    shift_cols = int(rng.integers(-max(2, int(cols * 0.12 * burst_strength)), max(3, int(cols * 0.12 * burst_strength) + 1)))
                    out_idx[r0:r1] = np.roll(out_idx[r0:r1], shift_cols, axis=1)
                    out_bri[r0:r1] = np.roll(out_bri[r0:r1], shift_cols, axis=1)
                    slices.append((r0 / rows, r1 / rows, int(shift_cols * 4)))

                # Corrupted character substitutions on a sparse random subset
                corrupt_prob = 0.09 * burst_strength
                corrupt_mask = (rng.random((rows, cols)) < corrupt_prob) & ((base_idx > 0) | (rng.random((rows, cols)) < 0.02))
                corrupt_chars = rng.integers(1, n_chars, size=(rows, cols), dtype=np.int32)
                out_idx[corrupt_mask] = corrupt_chars[corrupt_mask]
                out_bri[corrupt_mask] = np.clip(rng.uniform(0.45, 1.0, size=(rows, cols)).astype(np.float32), 0.0, 1.0)[corrupt_mask]

            return AnimationFrameResult(
                char_indices=out_idx,
                brightness=out_bri,
                glitch_slices=slices,
                rgb_split_px=float(rgb_split),
                flicker_gain=float(1.0 - 0.12 * burst_strength + rng.uniform(-0.04, 0.04) * burst_strength),
                zoom_center=(scy_norm, scx_norm),
                hud_lines=[f"SIGNAL DESYNC // ERR {int(burst_strength * 99):02d}%"] if self.config.show_terminal_hud else [],
            )

        if mode == "Eye Tracking Effect":
            # Preserves natural eye movement at maximum clarity with dynamic iris focus lock-on
            eye_boost = np.clip(frame.eye_mask * (0.42 + 0.35 * intensity), 0.0, 0.85)
            out_idx = base_idx.copy()
            # Keep surrounding background/hair slightly moodier so eyes command attention
            focus_falloff = 0.72 + 0.28 * np.clip(frame.subject_mask, 0.0, 1.0)
            out_bri = np.clip(base_bri * focus_falloff + eye_boost * 0.45 * (base_idx > 0), 0.0, 1.0)

            rgb_tint = np.ones((rows, cols, 3), dtype=np.float32)
            # Subtle white-hot iris highlight pulse tracking the actual eye coordinates
            pulse = 0.5 + 0.5 * math.sin(t_sec * 4.5)
            eye_hot = frame.eye_mask > 0.38
            rgb_tint[eye_hot] = 1.0 + (0.45 + 0.25 * pulse) * intensity

            overlays: List[Tuple[float, float, float]] = []
            if self.config.show_eye_reticle:
                for gy, gx in frame.eye_centers_grid:
                    ny = float(np.clip(gy / max(1.0, rows - 1), 0.05, 0.95))
                    nx = float(np.clip(gx / max(1.0, cols - 1), 0.05, 0.95))
                    # Subtle lock-on breathing radius
                    rad = 0.048 + 0.008 * pulse
                    overlays.append((ny, nx, rad))

            # Very gentle cinematic breathing zoom centered between the eyes
            if frame.eye_centers_grid:
                ey_mean = float(np.mean([p[0] for p in frame.eye_centers_grid])) / max(1.0, rows - 1)
                ex_mean = float(np.mean([p[1] for p in frame.eye_centers_grid])) / max(1.0, cols - 1)
            else:
                ey_mean, ex_mean = scy_norm, scx_norm
            zoom_f = 1.0 + 0.07 * intensity * _ease_in_out_cubic(progress)

            hud = []
            if self.config.show_terminal_hud:
                hud.append(f"EYE TRACK // LOCK ACTIVE")
                hud.append(f"GAZE [{ex_mean:.2f}, {ey_mean:.2f}]")

            return AnimationFrameResult(
                char_indices=out_idx,
                brightness=out_bri,
                rgb_tint=rgb_tint,
                zoom_factor=zoom_f,
                zoom_center=(ey_mean, ex_mean),
                eye_overlays=overlays,
                hud_lines=hud,
            )

        if mode == "Cinematic Zoom":
            # Smooth slow dolly zoom directly into the detected face/eyes or body centroid
            eased = _ease_in_out_cubic(progress)
            zoom_factor = 1.0 + (0.42 * intensity + 0.08) * eased
            # Subtle horizontal drift adds cinematic camera feel
            drift_x = math.sin(progress * math.pi) * 0.018 * intensity
            return AnimationFrameResult(
                char_indices=base_idx,
                brightness=np.clip(base_bri * (0.95 + 0.14 * eased), 0.0, 1.0),
                zoom_factor=float(zoom_factor),
                zoom_center=(scy_norm, float(np.clip(scx_norm + drift_x, 0.15, 0.85))),
                hud_lines=[f"OPTICAL ZOOM // {zoom_factor:.2f}x"] if self.config.show_terminal_hud else [],
            )

        if mode == "Terminal Animation":
            # Retro phosphor display: subtle character shimmer, progressive power-on, cursor blink
            power_on = _ease_out_quart(min(1.0, progress / 0.25))
            # Only a small percentage of edge/midtone cells gently breathe so face remains rock-solid
            flicker_wave = 0.90 + 0.10 * np.sin(t_sec * 8.5 + seeds["terminal_phase"])
            gentle_cells = (seeds["terminal_mask"] < 0.22 * intensity).astype(np.float32)
            cell_gain = 1.0 - gentle_cells * (1.0 - flicker_wave)

            out_idx = base_idx.copy()
            # Occasional subtle single-step glyph jitter strictly on dim contour cells
            dim_jitter = (
                (base_idx > 1)
                & (base_idx < max(3, n_chars // 2))
                & (seeds["terminal_mask"] < 0.03 * intensity)
                & (((frame_idx // 3) + seeds["glyph_phase"]) % 5 == 0)
            )
            out_idx[dim_jitter] = np.clip(out_idx[dim_jitter] - 1, 1, n_chars - 1)

            out_bri = np.clip(base_bri * cell_gain * power_on, 0.0, 1.0)
            # Subtle CRT power-line hum brightness modulation
            hum = 1.0 + 0.045 * intensity * math.sin(t_sec * 18.0)

            cursor = "_" if int(t_sec * 2.5) % 2 == 0 else " "
            hud = []
            if self.config.show_terminal_hud:
                hud.append(f"> ASCII_TERMINAL v2.6 {cursor}")
                hud.append(f"  FEED_OK // {cols}x{rows} @ {int(fps)}FPS")

            return AnimationFrameResult(
                char_indices=out_idx,
                brightness=out_bri,
                flicker_gain=float(hum),
                zoom_center=(scy_norm, scx_norm),
                hud_lines=hud,
            )

        if mode == "Wave Distortion":
            # Smooth traveling sinusoidal wave ripples across the ASCII rows
            row_idx = np.arange(rows, dtype=np.float32)
            col_idx = np.arange(cols, dtype=np.float32)
            amp_x = (1.5 + 4.8 * intensity)
            amp_y = (0.35 + 0.9 * intensity)

            # Row-dependent horizontal shift creates organic liquid terminal wave
            x_shifts = np.sin(row_idx * 0.24 - t_sec * 4.4) * amp_x
            # Subtle vertical ripple as well
            y_shifts = np.sin(col_idx * 0.14 + t_sec * 3.1) * amp_y

            src_y = np.rint(row_idx[:, None] + y_shifts[None, :]).astype(np.int32)
            src_x = np.rint(col_idx[None, :] + x_shifts[:, None]).astype(np.int32)
            src_y = np.clip(src_y, 0, rows - 1)
            src_x = np.clip(src_x, 0, cols - 1)

            out_idx = base_idx[src_y, src_x]
            out_bri = base_bri[src_y, src_x]

            # Highlight wave crests gently with extra phosphor glow
            crest = 0.5 + 0.5 * np.cos(row_idx[:, None] * 0.24 - t_sec * 4.4)
            out_bri = np.clip(out_bri * (0.88 + 0.24 * crest * intensity), 0.0, 1.0)

            return AnimationFrameResult(
                char_indices=out_idx,
                brightness=out_bri,
                zoom_center=(scy_norm, scx_norm),
                hud_lines=[f"WAVE FIELD // AMP {amp_x:.1f}ch"] if self.config.show_terminal_hud else [],
            )

        # Fallback: clean static frame
        return AnimationFrameResult(
            char_indices=base_idx,
            brightness=base_bri,
            zoom_center=(scy_norm, scx_norm),
        )

    def apply(
        self,
        frame: AsciiFrameData,
        frame_idx: int,
        total_frames: int,
        fps: float = 30.0,
    ) -> AnimationFrameResult:
        """Apply primary animation mode, with optional smooth transition to secondary mode."""
        primary = self._run_mode(self.config.mode, frame, frame_idx, total_frames, fps)
        sec = self.config.secondary_mode
        if not sec or sec == "None" or sec == self.config.mode:
            return primary

        progress = float(frame_idx) / max(1.0, float(total_frames - 1))
        t0 = float(self.config.transition_start)
        dur = max(0.05, float(self.config.transition_duration))
        if progress <= t0:
            return primary

        secondary = self._run_mode(sec, frame, frame_idx, total_frames, fps)
        if progress >= t0 + dur:
            return secondary

        # Smooth cosine blend between primary and secondary animations
        alpha = _cosine_blend((progress - t0) / dur)
        rows, cols = frame.char_indices.shape
        seeds = self._get_grid_seeds(rows, cols)
        pick_sec = seeds["reveal"] < alpha

        blended_idx = np.where(pick_sec, secondary.char_indices, primary.char_indices)
        blended_bri = (1.0 - alpha) * primary.brightness + alpha * secondary.brightness

        tint_p = primary.rgb_tint if primary.rgb_tint is not None else np.ones((rows, cols, 3), dtype=np.float32)
        tint_s = secondary.rgb_tint if secondary.rgb_tint is not None else np.ones((rows, cols, 3), dtype=np.float32)
        blended_tint = (1.0 - alpha) * tint_p + alpha * tint_s

        zoom_f = (1.0 - alpha) * primary.zoom_factor + alpha * secondary.zoom_factor
        zoom_cy = (1.0 - alpha) * primary.zoom_center[0] + alpha * secondary.zoom_center[0]
        zoom_cx = (1.0 - alpha) * primary.zoom_center[1] + alpha * secondary.zoom_center[1]

        return AnimationFrameResult(
            char_indices=blended_idx,
            brightness=np.clip(blended_bri, 0.0, 1.0).astype(np.float32),
            rgb_tint=blended_tint.astype(np.float32),
            scan_row=secondary.scan_row if alpha > 0.35 else primary.scan_row,
            zoom_factor=float(zoom_f),
            zoom_center=(float(zoom_cy), float(zoom_cx)),
            glitch_slices=secondary.glitch_slices if alpha >= 0.5 else primary.glitch_slices,
            rgb_split_px=(1.0 - alpha) * primary.rgb_split_px + alpha * secondary.rgb_split_px,
            flicker_gain=(1.0 - alpha) * primary.flicker_gain + alpha * secondary.flicker_gain,
            eye_overlays=secondary.eye_overlays if alpha >= 0.5 else primary.eye_overlays,
            hud_lines=secondary.hud_lines if alpha >= 0.5 else primary.hud_lines,
        )
