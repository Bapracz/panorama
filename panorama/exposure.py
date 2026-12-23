import numpy as np


def overlap_stats(warped: list[np.ndarray], masks: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    n = len(warped)
    counts = np.zeros((n, n))
    means = np.zeros((n, n, 3))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            both = masks[i] & masks[j]
            counts[i, j] = both.sum()
            if counts[i, j] > 0:
                means[i, j] = warped[i][both].mean(axis=0)
    return counts, means


def solve_gains(counts: np.ndarray, means: np.ndarray, sigma_n: float = 10.0,
                sigma_g: float = 0.3) -> np.ndarray:
    n = len(counts)
    gains = np.ones((n, 3))
    for c in range(3):
        I = means[..., c]
        A = -2 * counts * I * I.T / sigma_n ** 2
        np.fill_diagonal(A, (counts * (2 * I ** 2 / sigma_n ** 2 + 1 / sigma_g ** 2)).sum(axis=1))
        b = counts.sum(axis=1) / sigma_g ** 2
        isolated = np.diag(A) == 0
        A[isolated, isolated] = 1
        b[isolated] = 1
        gains[:, c] = np.linalg.solve(A, b)
    return gains


def apply_gain(img: np.ndarray, gain: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(img * gain + 0.5), 0, 255).astype(np.uint8)


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


def adjust_exposure(img: np.ndarray, stops: float) -> np.ndarray:
    if stops == 0:
        return img
    levels = np.arange(256) / 255
    lut = linear_to_srgb(np.clip(srgb_to_linear(levels) * 2.0 ** stops, 0, 1))
    return np.round(lut * 255).astype(np.uint8)[img]
