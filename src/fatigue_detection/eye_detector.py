import os

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision

from .constants import LEFT_EYE_INDICES, RIGHT_EYE_INDICES


class EyeDetector:
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        model_path = os.path.join(
            os.path.dirname(__file__), "..", "..", "models", "face_landmarker.task"
        )
        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def detect(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        self._timestamp_ms += 33
        result = self.landmarker.detect_for_video(mp_image, self._timestamp_ms)
        return result

    def get_eye_points(self, result):
        if not result.face_landmarks:
            return None, None

        landmarks = result.face_landmarks[0]

        left_eye = [(landmarks[i].x, landmarks[i].y) for i in LEFT_EYE_INDICES]
        right_eye = [(landmarks[i].x, landmarks[i].y) for i in RIGHT_EYE_INDICES]

        return left_eye, right_eye

    def draw_eye_landmarks(self, frame, result):
        if not result.face_landmarks:
            return frame

        h, w = frame.shape[:2]
        landmarks = result.face_landmarks[0]

        for indices, color in [(LEFT_EYE_INDICES, (0, 255, 0)), (RIGHT_EYE_INDICES, (0, 255, 0))]:
            pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices]
            for pt in pts:
                cv2.circle(frame, pt, 2, color, -1)

        return frame

    def release(self):
        self.landmarker.close()
