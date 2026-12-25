"""Face detection, eye landmark localization, and subject segmentation.

Supports MediaPipe (when available) with automatic graceful fallbacks to
OpenCV Haar Cascades and fast NumPy/SciPy studio-background matting so the
engine remains functional across diverse environments.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    import cv2  # type: ignore

    _HAS_CV2 = True
except Exception:
    cv2 = None
    _HAS_CV2 = False

try:
    import mediapipe as mp  # type: ignore

    _HAS_MEDIAPIPE = True
except Exception:
    mp = None
    _HAS_MEDIAPIPE = False

try:
    from scipy.ndimage import binary_fill_holes, gaussian_filter  # type: ignore

    _HAS_SCIPY = True
except Exception:
    binary_fill_holes = None
    gaussian_filter = None
    _HAS_SCIPY = False


def _smooth_mask(mask: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Smooth a float32 mask in [0, 1] using the fastest available backend."""
    mask = np.clip(mask.astype(np.float32), 0.0, 1.0)
    if sigma <= 0.1:
        return mask
    if _HAS_CV2:
        k = max(3, int(round(sigma * 4)) | 1)
        return cv2.GaussianBlur(mask, (k, k), sigmaX=sigma)
    if _HAS_SCIPY:
        return np.clip(gaussian_filter(mask, sigma=sigma), 0.0, 1.0).astype(np.float32)
    return mask


def _resize_mask(mask: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize a 2D float mask cleanly."""
    if mask.shape[0] == out_h and mask.shape[1] == out_w:
        return mask.astype(np.float32, copy=False)
    if _HAS_CV2:
        return cv2.resize(mask.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    # Nearest/bilinear fallback using PIL
    from PIL import Image

    pil = Image.fromarray(np.clip(mask * 255.0, 0, 255).astype(np.uint8), mode="L")
    pil = pil.resize((out_w, out_h), Image.BILINEAR)
    return np.asarray(pil, dtype=np.float32) / 255.0


def _uniform_bg_mask(rgb: np.ndarray, tol: float = 28.0) -> Optional[np.ndarray]:
    """Flood-fill uniform studio background (white, gray, solid color) from borders.

    Returns a float32 foreground mask in [0, 1] if a dominant uniform border
    background is detected; otherwise returns None so the caller can blend
    with MediaPipe or keep the full frame.
    """
    h, w = rgb.shape[:2]
    if h < 16 or w < 16:
        return None

    # Downsample for ultra-fast border analysis and BFS flood-fill
    scale = max(1.0, max(h, w) / 220.0)
    sh = max(16, int(round(h / scale)))
    sw = max(16, int(round(w / scale)))

    if _HAS_CV2:
        small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    else:
        from PIL import Image

        small = np.asarray(Image.fromarray(rgb).resize((sw, sh), Image.BILINEAR), dtype=np.float32)

    # Sample top, left, and right border pixels (person often touches bottom edge)
    border_pixels = np.concatenate(
        [
            small[0, :, :],
            small[1, :, :],
            small[: max(2, int(sh * 0.7)), 0, :],
            small[: max(2, int(sh * 0.7)), sw - 1, :],
        ],
        axis=0,
    )
    bg_color = np.median(border_pixels, axis=0)
    border_dist = np.linalg.norm(border_pixels - bg_color, axis=1)
    border_std = float(np.percentile(border_dist, 75))

    # Only trust border flood-fill when the border is genuinely uniform
    if border_std > 32.0:
        return None

    adaptive_tol = float(np.clip(max(tol, border_std * 2.1 + 12.0), 22.0, 52.0))
    dist_map = np.linalg.norm(small - bg_color[None, None, :], axis=2)

    is_bright_bg = float(np.mean(bg_color)) > 215.0
    bg_candidate = (dist_map <= adaptive_tol)
    if is_bright_bg:
        sat = np.max(small, axis=2) - np.min(small, axis=2)
        bg_candidate = bg_candidate | ((np.mean(small, axis=2) > 236.0) & (sat < 18.0))

    if _HAS_CV2:
        # Ultra-fast C++ flood-fill from uniform border pixels (~50x faster than Python BFS)
        cand_u8 = (bg_candidate.astype(np.uint8)) * 255
        ff_mask = np.zeros((sh + 2, sw + 2), dtype=np.uint8)

        # Seed sparse border points along top, left, and right edges
        step = max(1, min(sh, sw) // 28)
        for x in range(0, sw, step):
            if cand_u8[0, x] == 255:
                cv2.floodFill(cand_u8, ff_mask, (x, 0), 128, loDiff=0, upDiff=0, flags=4 | (255 << 8))
        for y in range(0, max(1, int(sh * 0.72)), step):
            if cand_u8[y, 0] == 255:
                cv2.floodFill(cand_u8, ff_mask, (0, y), 128, loDiff=0, upDiff=0, flags=4 | (255 << 8))
            if cand_u8[y, sw - 1] == 255:
                cv2.floodFill(cand_u8, ff_mask, (sw - 1, y), 128, loDiff=0, upDiff=0, flags=4 | (255 << 8))

        visited = (cand_u8 == 128)
    else:
        visited = np.zeros((sh, sw), dtype=np.bool_)
        queue: deque[Tuple[int, int]] = deque()
        for x in range(sw):
            if bg_candidate[0, x]:
                visited[0, x] = True
                queue.append((0, x))
        for y in range(sh):
            if bg_candidate[y, 0] and not visited[y, 0]:
                visited[y, 0] = True
                queue.append((y, 0))
            if bg_candidate[y, sw - 1] and not visited[y, sw - 1]:
                visited[y, sw - 1] = True
                queue.append((y, sw - 1))
        while queue:
            cy, cx = queue.popleft()
            if cy > 0 and not visited[cy - 1, cx] and bg_candidate[cy - 1, cx]:
                visited[cy - 1, cx] = True
                queue.append((cy - 1, cx))
            if cy + 1 < sh and not visited[cy + 1, cx] and bg_candidate[cy + 1, cx]:
                visited[cy + 1, cx] = True
                queue.append((cy + 1, cx))
            if cx > 0 and not visited[cy, cx - 1] and bg_candidate[cy, cx - 1]:
                visited[cy, cx - 1] = True
                queue.append((cy, cx - 1))
            if cx + 1 < sw and not visited[cy, cx + 1] and bg_candidate[cy, cx + 1]:
                visited[cy, cx + 1] = True
                queue.append((cy, cx + 1))

    bg_fraction = float(np.mean(visited))
    # Reject if flood fill barely matched anything or ate almost the entire image
    if bg_fraction < 0.06 or bg_fraction > 0.94:
        return None

    fg_small = (~visited).astype(np.float32)

    if _HAS_CV2:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_small = cv2.morphologyEx(fg_small, cv2.MORPH_CLOSE, kernel, iterations=2)
        fg_small = cv2.GaussianBlur(fg_small, (5, 5), 1.2)
    elif _HAS_SCIPY and binary_fill_holes is not None:
        fg_small = binary_fill_holes(fg_small > 0.5).astype(np.float32)
        fg_small = np.clip(gaussian_filter(fg_small, sigma=1.1), 0.0, 1.0)

    # Anti-halo trim for bright studio backgrounds (removes subtle white fringe)
    if is_bright_bg:
        border_band = (fg_small > 0.05) & (fg_small < 0.92)
        whiteness = np.mean(small, axis=2)
        fg_small[border_band & (whiteness > 225.0)] *= 0.25

    mask = _resize_mask(fg_small, h, w)
    return _smooth_mask(mask, sigma=max(1.0, min(h, w) * 0.0025))


def _ellipse_gaussian(h: int, w: int, cy: float, cx: float, ry: float, rx: float) -> np.ndarray:
    """Create a smooth elliptical Gaussian weight map in [0, 1]."""
    ys = (np.arange(h, dtype=np.float32)[:, None] - cy) / max(ry, 1.0)
    xs = (np.arange(w, dtype=np.float32)[None, :] - cx) / max(rx, 1.0)
    return np.exp(-0.5 * (ys * ys + xs * xs)).astype(np.float32)


@dataclass
class FaceDetectionResult:
    """Structured face detection and subject segmentation result."""

    found: bool
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    left_eye: Optional[Tuple[float, float]]
    right_eye: Optional[Tuple[float, float]]
    eye_radius: float
    nose_tip: Optional[Tuple[float, float]]
    mouth_center: Optional[Tuple[float, float]]
    mask: np.ndarray  # float32 (H, W) in [0, 1]
    face_weight_map: np.ndarray  # float32 (H, W) in [0, 1]
    eye_mask: np.ndarray  # float32 (H, W) in [0, 1]
    method: str


class FaceDetector:
    """Multi-backend face detector and foreground portrait segmenter."""

    def __init__(
        self,
        isolate_subject: bool = True,
        min_confidence: float = 0.45,
        detect_every_n: int = 1,
    ) -> None:
        self.isolate_subject = isolate_subject
        self.min_confidence = min_confidence
        self.detect_every_n = max(1, int(detect_every_n))
        self._face_mesh = None
        self._selfie_seg = None
        self._haar_face = None
        self._haar_eye = None
        self._frame_counter = 0
        self._last_result: Optional[FaceDetectionResult] = None
        self._init_backends()

    def reset_tracking(self) -> None:
        """Reset keyframe tracking cache before processing a new video."""
        self._frame_counter = 0
        self._last_result = None

    def _init_backends(self) -> None:
        # 1) Try legacy MediaPipe solutions (works cleanly on mediapipe <= 0.10.14 / Python 3.12 builds with solutions)
        if _HAS_MEDIAPIPE and hasattr(mp, "solutions"):
            try:
                if hasattr(mp.solutions, "face_mesh"):
                    self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                        static_image_mode=False,
                        max_num_faces=1,
                        refine_landmarks=True,
                        min_detection_confidence=self.min_confidence,
                        min_tracking_confidence=0.45,
                    )
            except Exception:
                self._face_mesh = None

            try:
                if hasattr(mp.solutions, "selfie_segmentation"):
                    self._selfie_seg = mp.solutions.selfie_segmentation.SelfieSegmentation(
                        model_selection=1
                    )
            except Exception:
                self._selfie_seg = None

        # 2) Load OpenCV Haar cascades as fast fallback
        if _HAS_CV2 and hasattr(cv2, "data"):
            try:
                face_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                eye_xml = cv2.data.haarcascades + "haarcascade_eye.xml"
                clf_face = cv2.CascadeClassifier(face_xml)
                clf_eye = cv2.CascadeClassifier(eye_xml)
                if not clf_face.empty():
                    self._haar_face = clf_face
                if not clf_eye.empty():
                    self._haar_eye = clf_eye
            except Exception:
                self._haar_face = None
                self._haar_eye = None

    def segment_subject(self, rgb_frame: np.ndarray) -> np.ndarray:
        """Isolate the human subject from background.

        Combines MediaPipe SelfieSegmentation (when available) with fast
        uniform-background flood-fill matting so white/studio backdrops and
        natural video backgrounds both isolate cleanly.
        """
        h, w = rgb_frame.shape[:2]
        if not self.isolate_subject:
            return np.ones((h, w), dtype=np.float32)

        mp_mask: Optional[np.ndarray] = None
        if self._selfie_seg is not None:
            try:
                res = self._selfie_seg.process(np.ascontiguousarray(rgb_frame))
                if res.segmentation_mask is not None:
                    raw = res.segmentation_mask.astype(np.float32)
                    # Crisp S-curve around 0.48 keeps hair edges soft without ghosting
                    mp_mask = np.clip((raw - 0.25) / 0.50, 0.0, 1.0)
                    mp_mask = _smooth_mask(mp_mask, sigma=1.6)
            except Exception:
                mp_mask = None

        uniform_mask = _uniform_bg_mask(rgb_frame)

        if mp_mask is not None and uniform_mask is not None:
            # Combine both masks conservatively to preserve hair while erasing white studio edges
            combined = np.clip(mp_mask * 0.65 + uniform_mask * 0.35, 0.0, 1.0)
            # Clear areas that are unmistakably uniform border background
            combined[uniform_mask < 0.08] *= 0.15
            return _smooth_mask(combined, sigma=1.2)
        if mp_mask is not None:
            return mp_mask
        if uniform_mask is not None:
            return uniform_mask

        # Fallback: gentle center-weighted foreground retention if no segmentation signal exists
        return np.ones((h, w), dtype=np.float32)

    def detect(self, rgb_frame: np.ndarray) -> FaceDetectionResult:
        """Detect face bbox, key facial landmarks, eyes, and subject mask."""
        h, w = rgb_frame.shape[:2]

        # Keyframe reuse for real-time video speed & ultra-smooth tracking stability
        use_cached = (
            self.detect_every_n > 1
            and self._last_result is not None
            and (self._frame_counter % self.detect_every_n) != 0
            and self._last_result.mask.shape == (h, w)
        )
        self._frame_counter += 1
        if use_cached and self._last_result is not None:
            return self._last_result

        mask = self.segment_subject(rgb_frame)

        found = False
        bbox = (int(w * 0.18), int(h * 0.08), int(w * 0.64), int(h * 0.64))
        left_eye: Optional[Tuple[float, float]] = None
        right_eye: Optional[Tuple[float, float]] = None
        nose_tip: Optional[Tuple[float, float]] = None
        mouth_center: Optional[Tuple[float, float]] = None
        method = "heuristic"

        # 1) MediaPipe Face Mesh (best precision including irises!)
        if self._face_mesh is not None:
            try:
                res = self._face_mesh.process(np.ascontiguousarray(rgb_frame))
                if res.multi_face_landmarks:
                    lms = res.multi_face_landmarks[0].landmark
                    xs = np.array([p.x * w for p in lms], dtype=np.float32)
                    ys = np.array([p.y * h for p in lms], dtype=np.float32)
                    x0 = max(0, int(np.floor(xs.min())))
                    y0 = max(0, int(np.floor(ys.min())))
                    x1 = min(w, int(np.ceil(xs.max())))
                    y1 = min(h, int(np.ceil(ys.max())))
                    if x1 - x0 > 12 and y1 - y0 > 12:
                        found = True
                        bbox = (x0, y0, x1 - x0, y1 - y0)
                        method = "mediapipe_mesh"

                        # Iris centers when refine_landmarks=True (468, 473); fallback to eye corners
                        if len(lms) >= 474:
                            left_eye = (float(lms[468].x * w), float(lms[468].y * h))
                            right_eye = (float(lms[473].x * w), float(lms[473].y * h))
                        else:
                            left_eye = (
                                float((lms[33].x + lms[133].x) * 0.5 * w),
                                float((lms[159].y + lms[145].y) * 0.5 * h),
                            )
                            right_eye = (
                                float((lms[362].x + lms[263].x) * 0.5 * w),
                                float((lms[386].y + lms[374].y) * 0.5 * h),
                            )
                        nose_tip = (float(lms[1].x * w), float(lms[1].y * h))
                        mouth_center = (
                            float((lms[13].x + lms[14].x) * 0.5 * w),
                            float((lms[13].y + lms[14].y) * 0.5 * h),
                        )
            except Exception:
                pass

        # 2) OpenCV Haar Cascade fallback (downscaled for real-time speed!)
        if not found and self._haar_face is not None and _HAS_CV2:
            try:
                det_scale = min(1.0, 420.0 / max(h, w))
                if det_scale < 0.99:
                    small_rgb = cv2.resize(
                        rgb_frame,
                        (max(32, int(round(w * det_scale))), max(32, int(round(h * det_scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                    gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
                else:
                    gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
                sh_g, sw_g = gray.shape[:2]
                faces = self._haar_face.detectMultiScale(
                    gray,
                    scaleFactor=1.12,
                    minNeighbors=5,
                    minSize=(max(24, sw_g // 12), max(24, sh_g // 12)),
                )
                if len(faces) > 0:
                    # Pick the largest detected face and map back to full resolution
                    fx_s, fy_s, fw_s, fh_s = max(faces, key=lambda b: b[2] * b[3])
                    inv = 1.0 / det_scale
                    fx = int(round(fx_s * inv))
                    fy = int(round(fy_s * inv))
                    fw = int(round(fw_s * inv))
                    fh = int(round(fh_s * inv))
                    found = True
                    bbox = (fx, fy, fw, fh)
                    method = "opencv_haar"

                    if self._haar_eye is not None:
                        roi = gray[fy_s : fy_s + int(fh_s * 0.62), fx_s : fx_s + fw_s]
                        eyes = self._haar_eye.detectMultiScale(
                            roi,
                            scaleFactor=1.1,
                            minNeighbors=4,
                            minSize=(max(8, fw_s // 10), max(8, fh_s // 12)),
                        )
                        if len(eyes) >= 2:
                            eyes_sorted = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
                            eyes_sorted = sorted(eyes_sorted, key=lambda e: e[0])
                            e0, e1 = eyes_sorted[0], eyes_sorted[1]
                            left_eye = ((fx_s + e0[0] + e0[2] * 0.5) * inv, (fy_s + e0[1] + e0[3] * 0.5) * inv)
                            right_eye = ((fx_s + e1[0] + e1[2] * 0.5) * inv, (fy_s + e1[1] + e1[3] * 0.5) * inv)
            except Exception:
                pass

        # 3) Foreground-geometry + dark-eye-band heuristic when detectors aren't available
        if not found:
            ys, xs = np.where(mask > 0.35)
            if ys.size > 64:
                x0, x1 = int(xs.min()), int(xs.max())
                y0, y1 = int(ys.min()), int(ys.max())
                fg_w = max(1, x1 - x0)
                fg_h = max(1, y1 - y0)
                # Find the widest face/head slice inside upper half of foreground (excluding hair top)
                row_counts = np.sum(mask > 0.35, axis=1)
                head_y0 = y0 + int(fg_h * 0.14)
                head_y1 = y0 + int(fg_h * 0.62)
                mid_y = (head_y0 + head_y1) // 2
                # Estimate horizontal face center from bright skin pixels inside head band
                gray = (0.299 * rgb_frame[..., 0] + 0.587 * rgb_frame[..., 1] + 0.114 * rgb_frame[..., 2]) / 255.0
                head_gray = gray[head_y0:head_y1, :]
                head_fg = mask[head_y0:head_y1, :] > 0.45
                skin_like = head_fg & (head_gray > 0.30) & (head_gray < 0.88)
                if np.sum(skin_like) > 40:
                    sy_idx, sx_idx = np.where(skin_like)
                    fy = head_y0 + int(np.percentile(sy_idx, 5))
                    fy_end = head_y0 + int(np.percentile(sy_idx, 95))
                    fx = int(np.percentile(sx_idx, 4))
                    fx_end = int(np.percentile(sx_idx, 96))
                    fw = max(16, fx_end - fx)
                    fh = max(16, fy_end - fy)
                    bbox = (fx, fy, fw, fh)
                    # Locate actual eye row using darkest horizontal gradient band inside upper half of face
                    e_band0 = fy + int(fh * 0.18)
                    e_band1 = fy + int(fh * 0.50)
                    if e_band1 > e_band0 + 4:
                        ex0 = fx + int(fw * 0.12)
                        ex1 = fx + int(fw * 0.88)
                        sub_g = gray[e_band0:e_band1, ex0:ex1]
                        # Eyes have both dark pupils AND strong local horizontal contrast (sclera vs iris)
                        row_std = np.std(sub_g, axis=1)
                        row_dark = 1.0 - np.mean(sub_g, axis=1)
                        eye_score = row_std * 1.4 + row_dark * 0.6
                        # Pick the second-half peak inside eyebrow+eye zone (eyebrows sit slightly higher)
                        ey_rel = int(np.argmax(eye_score[len(eye_score) // 4 :])) + len(eye_score) // 4
                        ey = float(e_band0 + ey_rel)
                        # Left & right eye horizontal centers via minimum brightness in each half
                        mid_c = sub_g.shape[1] // 2
                        half_slice = sub_g[max(0, ey_rel - 3) : min(sub_g.shape[0], ey_rel + 4), :]
                        if half_slice.size > 0:
                            col_dark = np.mean(half_slice, axis=0)
                            lx_rel = int(np.argmin(col_dark[: max(1, int(mid_c * 0.88))]))
                            rx_offset = int(mid_c * 1.12)
                            rx_rel = rx_offset + int(np.argmin(col_dark[min(sub_g.shape[1] - 1, rx_offset) :]))
                            left_eye = (float(ex0 + lx_rel), ey)
                            right_eye = (float(ex0 + rx_rel), ey)
                else:
                    fx = int(x0 + fg_w * 0.22)
                    fw = max(16, int(fg_w * 0.56))
                    fy = int(y0 + fg_h * 0.16)
                    fh = max(16, int(min(fg_h * 0.52, fw * 1.15)))
                    bbox = (fx, fy, fw, fh)
                    left_eye = (fx + fw * 0.31, mid_y)
                    right_eye = (fx + fw * 0.69, mid_y)

        fx, fy, fw, fh = bbox
        cx = fx + fw * 0.5
        cy = fy + fh * 0.5

        if left_eye is None or right_eye is None:
            left_eye = (fx + fw * 0.33, fy + fh * 0.41)
            right_eye = (fx + fw * 0.67, fy + fh * 0.41)
        if nose_tip is None:
            nose_tip = (cx, fy + fh * 0.59)
        if mouth_center is None:
            mouth_center = (cx, fy + fh * 0.77)

        inter_eye = float(np.hypot(right_eye[0] - left_eye[0], right_eye[1] - left_eye[1]))
        eye_radius = max(4.0, inter_eye * 0.24 if inter_eye > 8.0 else fw * 0.09)

        # Build soft face importance map + localized eye mask at compact scale for speed
        ms = min(1.0, 260.0 / max(h, w))
        mh = max(24, int(round(h * ms)))
        mw = max(24, int(round(w * ms)))
        fw_s = _ellipse_gaussian(mh, mw, cy * ms, cx * ms, fh * 0.58 * ms, fw * 0.56 * ms)
        em_s = np.maximum(
            _ellipse_gaussian(mh, mw, left_eye[1] * ms, left_eye[0] * ms, eye_radius * 0.72 * ms, eye_radius * 1.18 * ms),
            _ellipse_gaussian(mh, mw, right_eye[1] * ms, right_eye[0] * ms, eye_radius * 0.72 * ms, eye_radius * 1.18 * ms),
        )
        bb_s = np.maximum(
            _ellipse_gaussian(
                mh, mw, (left_eye[1] - eye_radius * 0.65) * ms, left_eye[0] * ms, eye_radius * 0.45 * ms, eye_radius * 1.25 * ms
            ),
            _ellipse_gaussian(
                mh, mw, (right_eye[1] - eye_radius * 0.65) * ms, right_eye[0] * ms, eye_radius * 0.45 * ms, eye_radius * 1.25 * ms
            ),
        )
        fw_s = np.clip(fw_s * 0.75 + em_s * 0.35 + bb_s * 0.20, 0.0, 1.0)
        face_weight = _resize_mask(fw_s, h, w)
        eye_mask = _resize_mask(em_s, h, w)

        result = FaceDetectionResult(
            found=found,
            bbox=bbox,
            left_eye=left_eye,
            right_eye=right_eye,
            eye_radius=eye_radius,
            nose_tip=nose_tip,
            mouth_center=mouth_center,
            mask=mask,
            face_weight_map=face_weight,
            eye_mask=eye_mask,
            method=method,
        )
        self._last_result = result
        return result

    def close(self) -> None:
        """Release MediaPipe resources cleanly."""
        if self._face_mesh is not None:
            try:
                self._face_mesh.close()
            except Exception:
                pass
            self._face_mesh = None
        if self._selfie_seg is not None:
            try:
                self._selfie_seg.close()
            except Exception:
                pass
            self._selfie_seg = None
