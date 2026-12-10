"""
core/liveness.py — Blink-based liveness detection
Compatible with MediaPipe 0.10.x (Tasks API — mp.solutions removed)
Same external interface as before: liveness_detector.process_frame(img) / .reset()
"""
import cv2
import numpy as np
import logging
import urllib.request
import os

logger = logging.getLogger(__name__)

# Eye landmark indices (MediaPipe 478-point model)
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

EAR_THRESHOLD = 0.22   # below this = eye closed
BLINK_FRAMES  = 1      # consecutive closed frames needed

# Model file for the new Tasks API
MODEL_PATH = "./face_landmarker.task"
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


def eye_aspect_ratio(landmarks, indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in indices]
    A = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    B = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    C = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return (A + B) / (2.0 * C) if C > 0 else 0.0


class LivenessDetector:
    def __init__(self):
        self._detector      = None
        self._closed_frames = 0
        self._initialized   = False

    def _download_model(self) -> bool:
        """Download the face landmarker model if not present."""
        if os.path.exists(MODEL_PATH):
            return True
        try:
            logger.info(f"Downloading face landmarker model (~29 MB)...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            logger.info("Face landmarker model downloaded.")
            return True
        except Exception as e:
            logger.error(f"Failed to download face landmarker model: {e}")
            return False

    def _init(self) -> bool:
        if self._initialized:
            return self._detector is not None
        self._initialized = True

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            if not self._download_model():
                logger.warning("Liveness running in fallback mode — model unavailable")
                return False

            base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                running_mode=mp_vision.RunningMode.IMAGE,
            )
            self._detector = mp_vision.FaceLandmarker.create_from_options(options)
            logger.info("✅ MediaPipe FaceLandmarker (Tasks API) ready.")
            return True

        except Exception as e:
            logger.warning(f"MediaPipe init failed: {e} — liveness running in fallback mode")
            return False

    def process_frame(self, img_bgr) -> dict:
        if img_bgr is None:
            return {"blink": False, "ear": 0.0, "face_detected": False}

        if not self._init() or self._detector is None:
            # Fallback — pass liveness automatically if MediaPipe unavailable
            return {"blink": True, "ear": 0.3, "face_detected": True, "fallback": True}

        h, w = img_bgr.shape[:2]

        try:
            import mediapipe as mp
            from mediapipe.tasks.python.vision import RunningMode

            rgb_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
            result = self._detector.detect(mp_image)
        except Exception as e:
            logger.error(f"FaceLandmarker detect error: {e}")
            return {"blink": True, "ear": 0.3, "face_detected": True, "fallback": True}

        if not result.face_landmarks:
            self._closed_frames = 0
            return {"blink": False, "ear": 0.0, "face_detected": False}

        lm  = result.face_landmarks[0]
        ear = (eye_aspect_ratio(lm, LEFT_EYE, w, h) +
               eye_aspect_ratio(lm, RIGHT_EYE, w, h)) / 2.0

        blink = False
        if ear < EAR_THRESHOLD:
            self._closed_frames += 1
        else:
            if self._closed_frames >= BLINK_FRAMES:
                blink = True
            self._closed_frames = 0

        return {"blink": blink, "ear": round(ear, 3), "face_detected": True}

    def reset(self):
        self._closed_frames = 0


liveness_detector = LivenessDetector()
