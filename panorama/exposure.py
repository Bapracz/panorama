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


def overlap_error(counts: np.ndarray, means: np.ndarray, gains: np.ndarray) -> float:
    corrected = means * gains[:, None, :]
    diff = np.abs(corrected - corrected.transpose(1, 0, 2)).mean(axis=2)
    total = counts.sum()
    return float((counts * diff).sum() / total) if total > 0 else 0.0


def apply_gain(img: np.ndarray, gain: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(img * gain + 0.5), 0, 255).astype(np.uint8)
