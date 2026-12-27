import numpy as np

from role6_model_training3 import DEFAULT_OUT, predict

MODEL_PATH = DEFAULT_OUT / "model.pkl"


def ensure_model():
    try:
        if MODEL_PATH.exists():
            predict(np.eye(40, dtype=np.uint8) * 255, MODEL_PATH)
            return
    except Exception:
        pass
    from train_model import train
    train()
    from role6_model_training3 import _BUNDLE_CACHE
    _BUNDLE_CACHE.clear()


def recognize(image):
    ensure_model()
    return predict(image, MODEL_PATH)
