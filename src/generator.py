import numpy as np

AMPLITUDE_RANGES = {
    "Грубый корм": (4.0, 4.5),
    "Комбикорм": (2.5, 3.0),
    "Жидкость": (1.5, 2.0),
}


def generate_uzdg_signal(feed_type, duration=5, fs=1000):
    t = np.linspace(0, duration, int(fs * duration))
    f0 = 5

    A_min, A_max = AMPLITUDE_RANGES[feed_type]
    amplitude = np.random.uniform(A_min, A_max)

    signal = amplitude * np.sin(2 * np.pi * f0 * t)
    noise = np.random.normal(0, 0.3, size=len(t))

    return t, signal + noise, amplitude
