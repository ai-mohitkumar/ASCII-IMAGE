"""Full-body detection and silhouette isolation module.

Uses MediaPipe Pose and SelfieSegmentation when available, with automatic
fallback to subject-mask silhouette geometry and Sobel contour extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from face_detector import FaceDetector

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


def _compute_edges(mask: np.ndarray) -> np.ndarray:
    """Compute normalized silhouette edge strength from a float32 mask."""
    if _HAS_CV2:
        gx = cv2.Sobel(mask, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(mask, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
    else:
        gy, gx = np.gradient(mask.astype(np.float32))
        mag = np.sqrt(gx * gx + gy * gy)
    peak = float(np.max(mag))
    if peak < 1e-6:
        return np.zeros_like(mask, dtype=np.float32)
    return np.clip(mag / peak, 0.0, 1.0).astype(np.float32)


@dataclass
class BodyDetectionResult:
    """Structured full-body detection and silhouette segmentation result."""

    found: bool
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    center: Tuple[float, float]  # (cx, cy)
    head_center: Optional[Tuple[float, float]]
    shoulders: Optional[Tuple[Tuple[float, float], Tuple[float, float]]]
    mask: np.ndarray  # float32 (H, W) in [0, 1]
    silhouette_edges: np.ndarray  # float32 (H, W) in [0, 1]
    method: str


class BodyDetector:
    """Full-body subject detector combining MediaPipe Pose with silhouette fallback."""

    def __init__(self, isolate_subject: bool = True, min_confidence: float = 0.45) -> None:
        self.isolate_subject = isolate_subject
        self.min_confidence = min_confidence
        self._pose = None
        self._segmenter = FaceDetector(isolate_subject=isolate_subject, min_confidence=min_confidence)
        self._init_pose()

    def _init_pose(self) -> None:
        if _HAS_MEDIAPIPE and hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            try:
                self._pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    smooth_landmarks=True,
                    enable_segmentation=self.isolate_subject,
                    min_detection_confidence=self.min_confidence,
                    min_tracking_confidence=0.45,
                )
            except Exception:
                self._pose = None

    def detect(self, rgb_frame: np.ndarray) -> BodyDetectionResult:
        """Detect full-body bounding box, head/shoulders, mask, and silhouette outline."""
        h, w = rgb_frame.shape[:2]
        mask = self._segmenter.segment_subject(rgb_frame)
        found = False
        bbox = (0, 0, w, h)
        head_center: Optional[Tuple[float, float]] = None
        shoulders: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
        method = "segmentation_silhouette"

        if self._pose is not None:
            try:
                res = self._pose.process(np.ascontiguousarray(rgb_frame))
                if self.isolate_subject and getattr(res, "segmentation_mask", None) is not None:
                    pose_mask = np.clip((res.segmentation_mask.astype(np.float32) - 0.25) / 0.50, 0.0, 1.0)
                    mask = np.clip(mask * 0.45 + pose_mask * 0.55, 0.0, 1.0)

                if res.pose_landmarks:
                    lms = res.pose_landmarks.landmark
                    vis_pts = [(p.x * w, p.y * h) for p in lms if p.visibility > 0.35]
                    if len(vis_pts) >= 4:
                        xs = np.array([p[0] for p in vis_pts], dtype=np.float32)
                        ys = np.array([p[1] for p in vis_pts], dtype=np.float32)
                        pad_x = max(12.0, (xs.max() - xs.min()) * 0.16)
                        pad_y = max(12.0, (ys.max() - ys.min()) * 0.12)
                        x0 = max(0, int(xs.min() - pad_x))
                        y0 = max(0, int(ys.min() - pad_y))
                        x1 = min(w, int(xs.max() + pad_x))
                        y1 = min(h, int(ys.max() + pad_y))
                        if x1 - x0 > 16 and y1 - y0 > 16:
                            found = True
                            bbox = (x0, y0, x1 - x0, y1 - y0)
                            method = "mediapipe_pose"
                            head_center = (float(lms[0].x * w), float(lms[0].y * h))
                            shoulders = (
                                (float(lms[11].x * w), float(lms[11].y * h)),
                                (float(lms[12].x * w), float(lms[12].y * h)),
                            )
            except Exception:
                pass

        if not found:
            ys, xs = np.where(mask > 0.30)
            if ys.size > 128:
                x0, x1 = int(xs.min()), int(xs.max())
                y0, y1 = int(ys.min()), int(ys.max())
                bbox = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
                found = True
                bw = bbox[2]
                bh = bbox[3]
                head_center = (x0 + bw * 0.5, y0 + bh * 0.18)

        bx, by, bw, bh = bbox
        center = (bx + bw * 0.5, by + bh * 0.5)
        edges = _compute_edges(mask)

        return BodyDetectionResult(
            found=found,
            bbox=bbox,
            center=center,
            head_center=head_center,
            shoulders=shoulders,
            mask=mask,
            silhouette_edges=edges,
            method=method,
        )

    def close(self) -> None:
        """Release MediaPipe Pose and segmenter resources."""
        if self._pose is not None:
            try:
                self._pose.close()
            except Exception:
                pass
            self._pose = None
        self._segmenter.close()
