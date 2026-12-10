import cv2
import base64
import numpy as np
from insightface.app import FaceAnalysis
import logging

logger = logging.getLogger(__name__)


class FaceIDService:
    def __init__(self):
        logger.info("Initializing InsightFace (CPU)…")
        self.app = FaceAnalysis(providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(640, 640))
        logger.info("InsightFace ready.")

    def decode_image(self, base64_string: str):
        try:
            if "," in base64_string:
                base64_string = base64_string.split(",")[1]
            img_data = base64.b64decode(base64_string)
            arr = np.frombuffer(img_data, np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception as e:
            logger.error(f"Image decode error: {e}")
            return None

    def get_embedding(self, img) -> np.ndarray | None:
        if img is None:
            return None
        try:
            faces = self.app.get(img)
            return faces[0].embedding if faces else None
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            return None


face_service = FaceIDService()
