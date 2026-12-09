"""Face detection + similarity-transform alignment.

Primary: MediaPipe FaceMesh (eye landmarks -> rotation/scale/translation).
Fallbacks: OpenCV Haar cascade (crop only) -> optional center crop.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Landmark indices (468-point FaceMesh topology) around each eye contour.
_EYE_A_IDX = (33, 133, 160, 159, 158, 144, 145, 153)
_EYE_B_IDX = (362, 263, 385, 386, 387, 373, 374, 380)


class DetectionMethod(str, Enum):
    MEDIAPIPE = "mediapipe"
    HAAR = "haar"
    CENTER = "center_crop"


@dataclass(frozen=True)
class AlignerConfig:
    output_size: int = 224
    eye_dist: float = 0.34        # inter-eye distance / output_size
    eye_y: float = 0.36           # vertical eye position / output_size
    max_faces: int = 1
    static_image_mode: bool = True   # True for photos, False for video (enables tracking)
    min_detection_confidence: float = 0.5
    haar_fallback: bool = True
    center_fallback: bool = False    # useful for datasets, NOT for video
    haar_margin: float = 1.25
    align: bool = True               # False -> plain square crop (ablation baseline)
    crop_margin: float = 1.3         # side = landmark-bbox size * margin (no-align mode


@dataclass(frozen=True)
class AlignedFace:
    image: np.ndarray                      # BGR uint8, (size, size, 3)
    bbox: tuple[int, int, int, int]        # x1, y1, x2, y2 in the source image
    method: DetectionMethod
    roll_deg: float | None = None          # in-plane head rotation that was corrected


class FaceAligner:
    """Detects faces and returns cropped, aligned face images."""

    def __init__(self, config: AlignerConfig | None = None) -> None:
        self.cfg = config or AlignerConfig()
        self._mesh = self._init_mediapipe()
        self._haar = self._init_haar() if self.cfg.haar_fallback else None
        if self._mesh is None and self._haar is None:
            raise RuntimeError("No face detector available (MediaPipe and Haar both disabled/failed).")

    # ---------------------------------------------------------------- public
    def process(self, image_bgr: np.ndarray) -> list[AlignedFace]:
        """Return aligned faces sorted by bbox area (largest first)."""
        faces = self._detect_mediapipe(image_bgr) if self._mesh else []
        if not faces and self._haar is not None:
            faces = self._detect_haar(image_bgr)
        if not faces and self.cfg.center_fallback:
            faces = [self._center_crop(image_bgr)]
        return faces

    def close(self) -> None:
        if self._mesh is not None:
            self._mesh.close()
            self._mesh = None

    def __enter__(self) -> "FaceAligner":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------- detectors
    def _init_mediapipe(self):
        try:
            import mediapipe as mp

            return mp.solutions.face_mesh.FaceMesh(
                static_image_mode=self.cfg.static_image_mode,
                max_num_faces=self.cfg.max_faces,
                refine_landmarks=False,
                min_detection_confidence=self.cfg.min_detection_confidence,
                min_tracking_confidence=0.5,
            )
        except (ImportError, AttributeError) as exc:
            logger.warning("MediaPipe unavailable (%s). Falling back to Haar cascade.", exc)
            return None

    @staticmethod
    def _init_haar() -> cv2.CascadeClassifier:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(path)
        if cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade: {path}")
        return cascade

    def _detect_mediapipe(self, image_bgr: np.ndarray) -> list[AlignedFace]:
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return []

        faces = []
        for landmarks in result.multi_face_landmarks:
            pts = np.array([(p.x * w, p.y * h) for p in landmarks.landmark], dtype=np.float32)
            faces.append(
                self._align_from_landmarks(image_bgr, pts) if self.cfg.align
                else self._crop_from_landmarks(image_bgr, pts)
            )
        return sorted(faces, key=lambda f: _bbox_area(f.bbox), reverse=True)

    def _detect_haar(self, image_bgr: np.ndarray) -> list[AlignedFace]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        boxes = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[: self.cfg.max_faces]

        faces = []
        for x, y, w, h in boxes:
            side = max(w, h) * self.cfg.haar_margin
            crop = self._square_crop(image_bgr, x + w / 2, y + h / 2, side)
            bbox = _clip_bbox(x, y, x + w, y + h, image_bgr.shape)
            faces.append(AlignedFace(crop, bbox, DetectionMethod.HAAR))
        return faces

    # ------------------------------------------------------------- geometry
    def _align_from_landmarks(self, image: np.ndarray, pts: np.ndarray) -> AlignedFace:
        size = self.cfg.output_size
        eye_a = pts[list(_EYE_A_IDX)].mean(axis=0)
        eye_b = pts[list(_EYE_B_IDX)].mean(axis=0)
        left, right = (eye_a, eye_b) if eye_a[0] <= eye_b[0] else (eye_b, eye_a)

        delta = right - left
        angle = float(np.degrees(np.arctan2(delta[1], delta[0])))   # head roll
        scale = (self.cfg.eye_dist * size) / max(float(np.hypot(*delta)), 1e-6)
        center = (left + right) / 2.0

        # Rotate+scale around the eye midpoint, then move it to its canonical position.
        matrix = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, scale)
        matrix[0, 2] += size * 0.5 - center[0]
        matrix[1, 2] += size * self.cfg.eye_y - center[1]
        aligned = self._warp(image, matrix, scale)

        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        bbox = _clip_bbox(x1, y1, x2, y2, image.shape)
        return AlignedFace(aligned, bbox, DetectionMethod.MEDIAPIPE, roll_deg=angle)

    def _crop_from_landmarks(self, image: np.ndarray, pts: np.ndarray) -> AlignedFace:
        """Same detector, no rotation/scale normalisation: just a square crop around the face."""
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        side = max(x2 - x1, y2 - y1) * self.cfg.crop_margin
        crop = self._square_crop(image, (x1 + x2) / 2, (y1 + y2) / 2, side)
        return AlignedFace(crop, _clip_bbox(x1, y1, x2, y2, image.shape), DetectionMethod.MEDIAPIPE)
    
    def _center_crop(self, image: np.ndarray) -> AlignedFace:
        h, w = image.shape[:2]
        side = min(h, w)
        crop = self._square_crop(image, w / 2, h / 2, side)
        bbox = _clip_bbox(w / 2 - side / 2, h / 2 - side / 2, w / 2 + side / 2, h / 2 + side / 2, image.shape)
        return AlignedFace(crop, bbox, DetectionMethod.CENTER)

    def _square_crop(self, image: np.ndarray, cx: float, cy: float, side: float) -> np.ndarray:
        size = self.cfg.output_size
        scale = size / side
        matrix = np.array(
            [[scale, 0, size / 2 - scale * cx], [0, scale, size / 2 - scale * cy]], dtype=np.float32
        )
        return self._warp(image, matrix, scale)

    def _warp(self, image: np.ndarray, matrix: np.ndarray, scale: float) -> np.ndarray:
        size = self.cfg.output_size
        interp = cv2.INTER_LINEAR if scale < 1 else cv2.INTER_CUBIC
        return cv2.warpAffine(
            image, matrix, (size, size), flags=interp, borderMode=cv2.BORDER_REPLICATE
        )


def _bbox_area(b: tuple[int, int, int, int]) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _clip_bbox(x1, y1, x2, y2, shape) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    return (
        int(max(0, x1)), int(max(0, y1)),
        int(min(w - 1, x2)), int(min(h - 1, y2)),
    )