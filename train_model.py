from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.preprocessing import LabelEncoder

from role4_drawing_engine import IMG_SIZE, prepare_image
from role6_model_training3 import DEFAULT_OUT, build_vector, extract_groups, make_model

GROUPS = ["hog", "skel_chain_zoning"]
FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX,
         cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX]


def jitter(img, rng):
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-15, 15), rng.uniform(0.85, 1.1))
    m[0, 1] += rng.uniform(-0.2, 0.2)
    return cv2.warpAffine(img, m, (w, h))


def samples():
    rng = np.random.default_rng(42)
    digits = load_digits()
    for small, label in zip(digits.images, digits.target):
        big = cv2.resize((small * 255 / 16).astype(np.uint8), (112, 112), interpolation=cv2.INTER_CUBIC)
        yield jitter(big, rng), label
    for label in range(10):
        for i in range(150):
            img = np.zeros((160, 160), np.uint8)
            cv2.putText(img, str(label), (45, 115), FONTS[i % len(FONTS)], 3.2, 255,
                        int(rng.integers(3, 10)), cv2.LINE_AA)
            yield jitter(img, rng), label


def train(out_dir=DEFAULT_OUT):
    X, y = [], []
    for img, label in samples():
        X.append(build_vector(extract_groups(prepare_image(img)), GROUPS))
        y.append(str(label))
    encoder = LabelEncoder().fit(y)
    model = make_model("SVM", probability=True).fit(np.vstack(X), encoder.transform(y))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "label_encoder": encoder, "groups": GROUPS,
                 "classes": list(encoder.classes_), "model_name": "SVM",
                 "image_size": IMG_SIZE}, out_dir / "model.pkl")
    return out_dir / "model.pkl"


if __name__ == "__main__":
    print("Saved:", train())
