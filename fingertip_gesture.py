import math
from collections import Counter, deque

import cv2
import numpy as np

FINGER_WIDTH_RATIO = 0.8
FINGER_REACH_RATIO = 1.8
FINGER_LENGTH_RATIO = 0.9
POINT_REACH_RATIO = 1.8

GAP_DEPTH_RATIO = 0.55
OPEN_HAND_GAPS = 3

GESTURES = {
    0: "stop",
    1: "draw",
    2: "stop",
    3: "predict",
    4: "clear",
    5: "clear",
}


def count_finger_gaps(contour, palm_radius):
    hull = cv2.convexHull(contour, returnPoints=False)
    try:
        defects = cv2.convexityDefects(contour, hull)
    except cv2.error:
        return 0
    if defects is None:
        return 0
    gaps = 0
    for start, end, far, depth in defects.reshape(-1, 4):
        if depth / 256.0 <= palm_radius * GAP_DEPTH_RATIO:
            continue
        a = contour[start][0] - contour[far][0]
        b = contour[end][0] - contour[far][0]
        cosine = float(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)
        if cosine > math.cos(math.radians(95)):
            gaps += 1
    return gaps


def get_fingertip(mask, min_contour_area=4000):
    if mask is None or mask.size == 0:
        return None, None, "none", 0

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    large_contours = [contour for contour in contours if cv2.contourArea(contour) > min_contour_area]
    if not large_contours:
        return None, None, "none", 0
    hand_contour = max(large_contours, key=cv2.contourArea)

    hand_only = np.zeros_like(mask)
    cv2.drawContours(hand_only, [hand_contour], -1, 255, cv2.FILLED)

    distance_map = cv2.distanceTransform(hand_only, cv2.DIST_L2, 5)
    _, palm_radius, _, palm_center = cv2.minMaxLoc(distance_map)
    palm_x, palm_y = palm_center
    if palm_radius <= 5:
        return None, None, "none", 0

    hull = cv2.convexHull(hand_contour)
    hull_points = hull[:, 0, :]

    fingertip = None
    farthest_distance = -1.0
    for point_x, point_y in hull_points:
        if point_y > palm_y + palm_radius * 0.5:
            continue
        distance = math.hypot(point_x - palm_x, point_y - palm_y)
        if distance > farthest_distance:
            farthest_distance = distance
            fingertip = (int(point_x), int(point_y))
    if fingertip is None:
        return None, None, "none", 0

    outline = cv2.findContours(hand_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0][:, 0, :]
    near = outline[np.linalg.norm(outline - np.array(fingertip), axis=1) <= palm_radius * 0.35]
    smooth_tip = tuple(int(v) for v in np.round(near.mean(axis=0))) if len(near) else fingertip

    radius = palm_radius * FINGER_WIDTH_RATIO / 2
    core = (distance_map > radius).astype(np.uint8)
    palm_only = (cv2.distanceTransform(1 - core, cv2.DIST_L2, 5) <= radius).astype(np.uint8) * 255
    thin_parts = cv2.subtract(hand_only, palm_only)
    thin_parts[int(palm_y + palm_radius * 0.5):] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(thin_parts, connectivity=8)

    fingers = 0
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < (palm_radius * 0.25) ** 2:
            continue
        left, top, width, height = stats[label, :4]
        ys, xs = np.nonzero(labels[top:top + height, left:left + width] == label)
        reach = np.hypot(xs + left - palm_x, ys + top - palm_y)
        if reach.max() > palm_radius * FINGER_REACH_RATIO and reach.max() - reach.min() > palm_radius * FINGER_LENGTH_RATIO:
            fingers += 1
    fingers = min(fingers, 5)
    if fingers == 0 and farthest_distance > palm_radius * POINT_REACH_RATIO:
        fingers = 1

    if count_finger_gaps(hand_contour, palm_radius) >= OPEN_HAND_GAPS:
        fingers = 5

    gesture = GESTURES.get(fingers, "stop")
    return smooth_tip[0], smooth_tip[1], gesture, fingers


if __name__ == "__main__":
    from hand_segmentation import get_hand_mask, set_background

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open the camera. Try VideoCapture(1).")

    gesture_history = deque(maxlen=5)

    while True:
        is_read, frame = camera.read()
        if not is_read:
            break
        frame = cv2.flip(frame, 1)

        mask = get_hand_mask(frame)
        x, y, raw_gesture, fingers = get_fingertip(mask)

        if raw_gesture != "none":
            gesture_history.append(raw_gesture)
            smooth_gesture = Counter(gesture_history).most_common(1)[0][0]
        else:
            gesture_history.clear()
            smooth_gesture = "none"

        if x is not None and y is not None:
            cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)

        label = f"{smooth_gesture} (fingers: {fingers})" if raw_gesture != "none" else "none"
        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow("B = background, C = clear bg, Q = quit", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("b"):
            set_background(frame)
            print("background saved")
        elif key == ord("c"):
            set_background(None)
            print("background cleared")
        elif key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()