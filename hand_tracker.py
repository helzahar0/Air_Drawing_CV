
from fingertip_gesture import GESTURES, get_fingertip
from hand_segmentation import get_hand_mask


class HandTracker:
    def __init__(self):
        print("Hand tracking: Classical Computer Vision (OpenCV)")

    def __call__(self, frame):
        if frame is None:
            return None, None, "none", 0, None

        mask = get_hand_mask(frame)

        if mask is None:
            return None, None, "none", 0, None

        x, y, gesture, fingers = get_fingertip(mask)

        return x, y, gesture, fingers, mask
