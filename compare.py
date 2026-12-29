import cv2
import numpy as np


def frames(p):
    cap = cv2.VideoCapture(str(p))
    out = []
    for f in np.linspace(0.05, 0.95, 12):
        cap.set(1, int(f * cap.get(7)))
        ok, b = cap.read()
        if not ok:
            raise ValueError(p)
        out.append(cv2.resize(b, (64, 64), interpolation=cv2.INTER_AREA))
    cap.release()
    return np.array(out, dtype="float32")


def compare(a, b):
    x, y = frames(a), frames(b)
    return np.abs(x - y).mean((1, 2, 3)), np.abs(np.diff(x, axis=0)).mean()
