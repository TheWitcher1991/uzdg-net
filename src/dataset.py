import numpy as np

from src.generator import generate_uzdg_signal

LABELS = {"Грубый корм": 0, "Комбикорм": 1, "Жидкость": 2}


def build_dataset(samples=200):
    X, y = [], []
    meta = []

    for feed, label in LABELS.items():
        for _ in range(samples):
            t, sig, amp = generate_uzdg_signal(feed)
            X.append(sig)
            y.append(label)
            meta.append({"feed": feed, "amplitude": amp, "signal": sig})

    return np.array(X), np.array(y), meta
