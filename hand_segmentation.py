import os
import time
import warnings

import cv2
import numpy as np

YCRCB_LOWER = (0, 133, 77)
YCRCB_UPPER = (255, 173, 135)
HSV_SKIN_RANGES = (
    ((0, 25, 50), (20, 150, 255)),
    ((160, 25, 50), (180, 150, 255)),
)
BACKGROUND_DIFF_THRESHOLD = 25
BACKGROUND_UPDATE_RATE = 0.05
HAND_SAFE_MARGIN = 31
GAIN_LIMITS = (0.7, 1.4)
MAX_PROCESSING_WIDTH = 640

_background = None
_background_input_shape = None
_warned_shape_mismatch = False
_current_input_shape = None


def _validate(frame):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3):
        raise ValueError("frame must be a BGR uint8 image with shape (H, W, 3)")


def _prepare(frame):
    height, width = frame.shape[:2]
    if width > MAX_PROCESSING_WIDTH:
        new_size = (MAX_PROCESSING_WIDTH, max(1, round(height * MAX_PROCESSING_WIDTH / width)))
        frame = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(frame, (5, 5), 0)


def set_background(frame):
    global _background, _background_input_shape, _warned_shape_mismatch
    _warned_shape_mismatch = False
    if frame is None:
        _background, _background_input_shape = None, None
        return
    _validate(frame)
    _background = _prepare(frame).astype(np.float32)
    _background_input_shape = frame.shape


def _skin_color_mask(blurred_frame):
    ycrcb_frame = cv2.cvtColor(blurred_frame, cv2.COLOR_BGR2YCrCb)
    hsv_frame = cv2.cvtColor(blurred_frame, cv2.COLOR_BGR2HSV)
    ycrcb_mask = cv2.inRange(ycrcb_frame, YCRCB_LOWER, YCRCB_UPPER)
    hsv_mask = np.zeros_like(ycrcb_mask)
    for lower, upper in HSV_SKIN_RANGES:
        hsv_mask = cv2.bitwise_or(hsv_mask, cv2.inRange(hsv_frame, lower, upper))
    return cv2.bitwise_and(ycrcb_mask, hsv_mask)


def _background_difference(blurred_frame):
    global _warned_shape_mismatch
    if _background is None:
        return None
    if _background_input_shape != _current_input_shape:
        if not _warned_shape_mismatch:
            warnings.warn("frame size differs from the background size; "
                          "ignoring the background. Call set_background() again.")
            _warned_shape_mismatch = True
        return None
    background_gray = cv2.cvtColor(_background.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    frame_gray = cv2.cvtColor(blurred_frame, cv2.COLOR_BGR2GRAY)
    gain = (float(np.median(background_gray[::4, ::4])) + 1.0) / (float(np.median(frame_gray[::4, ::4])) + 1.0)
    gain = float(np.clip(gain, *GAIN_LIMITS))
    compensated = np.clip(blurred_frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    difference = cv2.absdiff(compensated, _background.astype(np.uint8))
    return cv2.cvtColor(difference, cv2.COLOR_BGR2GRAY)


def get_hand_mask(frame):
    global _current_input_shape
    _validate(frame)
    _current_input_shape = frame.shape
    blurred_frame = _prepare(frame)

    skin_mask = _skin_color_mask(blurred_frame)

    difference_gray = _background_difference(blurred_frame)
    if difference_gray is not None:
        changed_mask = cv2.inRange(difference_gray, BACKGROUND_DIFF_THRESHOLD, 255)
        skin_mask = cv2.bitwise_and(skin_mask, changed_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
    closed_mask = cv2.morphologyEx(opened_mask, cv2.MORPH_CLOSE, kernel)

    component_count, component_labels, component_stats, _ = cv2.connectedComponentsWithStats(
        closed_mask, connectivity=8)
    if component_count <= 1:
        hand_mask = np.zeros_like(closed_mask)
    else:
        largest_label = 1 + np.argmax(component_stats[1:, cv2.CC_STAT_AREA])
        hand_mask = np.where(component_labels == largest_label, 255, 0).astype(np.uint8)
        outline, _ = cv2.findContours(hand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(hand_mask, outline, -1, 255, cv2.FILLED)

    if difference_gray is not None:
        margin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (HAND_SAFE_MARGIN, HAND_SAFE_MARGIN))
        near_hand = cv2.dilate(hand_mask, margin_kernel) > 0
        learn_area = (difference_gray < BACKGROUND_DIFF_THRESHOLD) & ~near_hand
        _background[learn_area] += BACKGROUND_UPDATE_RATE * (
            blurred_frame[learn_area].astype(np.float32) - _background[learn_area])

    if hand_mask.shape != frame.shape[:2]:
        hand_mask = cv2.resize(hand_mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    return hand_mask


if __name__ == "__main__":
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open the camera. Try cv2.VideoCapture(1).")

    print("Keys: B = save background (hand out of view), C = clear background, "
          "S = save image, Q = quit")
    while True:
        is_read, frame = camera.read()
        if not is_read:
            break
        frame = cv2.flip(frame, 1)

        hand_mask = get_hand_mask(frame)
        mask_bgr = cv2.cvtColor(hand_mask, cv2.COLOR_GRAY2BGR)
        shown = np.hstack([frame, mask_bgr])
        cv2.imshow("Frame | Mask  (B = background, C = clear, S = save, Q = quit)", shown)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("b"):
            set_background(frame)
            print("Background saved")
        elif key == ord("c"):
            set_background(None)
            print("Background cleared")
        elif key == ord("s"):
            save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     f"sample_{int(time.time())}.png")
            cv2.imwrite(save_path, shown)
            print("Saved to:", save_path)
        elif key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()