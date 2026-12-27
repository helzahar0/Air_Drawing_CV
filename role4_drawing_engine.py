import cv2
import numpy as np
from skimage.feature import hog

IMG_SIZE = 28


def prepare_image(image):
    img = np.asarray(image).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:].astype(np.float32) / 255
        img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    border_src = img if img.ndim == 2 else img.min(axis=2)
    border = np.concatenate([border_src[0], border_src[-1], border_src[:, 0], border_src[:, -1]])
    light_paper = np.median(border) > 127
    if img.ndim == 3:
        img = img.min(axis=2) if light_paper else img.max(axis=2)
    ink = 255 - img if light_paper else img
    empty = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
    if ink.max() < 40:
        return empty
    _, binary = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    points = cv2.findNonZero(binary)
    if points is None:
        return empty
    x, y, w, h = cv2.boundingRect(points)
    crop = binary[y:y + h, x:x + w]
    scale = 20 / max(w, h)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    out = empty.copy()
    top, left = (IMG_SIZE - size[1]) // 2, (IMG_SIZE - size[0]) // 2
    out[top:top + size[1], left:left + size[0]] = np.where(small > 60, 255, 0)
    return out


def hog_features(img):
    return hog(img, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2)).astype(np.float32)
