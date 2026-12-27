import math
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from fingertip_gesture import GESTURES, get_fingertip
from hand_segmentation import get_hand_mask

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_FILE = Path(__file__).resolve().parent / "hand_landmarker.task"
CHAINS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)]


def count_fingers(points):
    wrist = points[0]
    return sum(math.dist(points[tip], wrist) > 1.15 * math.dist(points[tip - 2], wrist)
               for tip in (8, 12, 16, 20))


class HandTracker:
    def __init__(self):
        self.detector = None
        self.last_ms = 0
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
            if not MODEL_FILE.exists():
                print("Downloading hand model (first run only)...")
                partial = MODEL_FILE.with_suffix(".part")
                urllib.request.urlretrieve(MODEL_URL, partial)
                partial.replace(MODEL_FILE)
            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=MODEL_FILE.read_bytes()),
                running_mode=vision.RunningMode.VIDEO, num_hands=1,
                min_hand_detection_confidence=0.6, min_tracking_confidence=0.5)
            self.detector = vision.HandLandmarker.create_from_options(options)
            self.mp = mp
            print("Hand tracking: MediaPipe")
        except Exception as error:
            print(f"Hand tracking: BASIC mode (MediaPipe not available: {error})")

    def __call__(self, frame):
        if self.detector is None:
            mask = get_hand_mask(frame)
            return (*get_fingertip(mask), mask)
        h, w = frame.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        self.last_ms = max(self.last_ms + 1, int(time.monotonic() * 1000))
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = self.detector.detect_for_video(image, self.last_ms)
        if not result.hand_landmarks:
            return None, None, "none", 0, mask
        points = [(int(p.x * w), int(p.y * h)) for p in result.hand_landmarks[0]]
        for chain in CHAINS:
            cv2.polylines(mask, [np.array([points[i] for i in chain])], False, 255, 6)
        fingers = count_fingers(points)
        x, y = points[8]
        return min(max(x, 0), w - 1), min(max(y, 0), h - 1), GESTURES[fingers], fingers, mask
