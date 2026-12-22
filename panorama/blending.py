from collections.abc import Iterable

import numpy as np

def feather_weights(H: np.ndarray, shape: tuple[int, ...], out_size: tuple[int, int],
                    mask: np.ndarray) -> np.ndarray:
    h, w = shape[:2]
    Hinv = np.linalg.inv(H)
    ys, xs = np.nonzero(mask)
    den = Hinv[2, 0] * xs + Hinv[2, 1] * ys + Hinv[2, 2]
    sx = (Hinv[0, 0] * xs + Hinv[0, 1] * ys + Hinv[0, 2]) / den
    sy = (Hinv[1, 0] * xs + Hinv[1, 1] * ys + Hinv[1, 2]) / den

    wx = np.minimum(sx + 1, w - sx) / ((w + 1) / 2)
    wy = np.minimum(sy + 1, h - sy) / ((h + 1) / 2)
    weights = np.zeros((out_size[1], out_size[0]), np.float32)
    weights[ys, xs] = wx * wy
    return weights


def feather_blend(layers: Iterable[tuple[np.ndarray, np.ndarray]],
                  out_size: tuple[int, int]) -> np.ndarray:
    w_out, h_out = out_size
    acc = np.zeros((h_out, w_out, 3), np.float32)
    total = np.zeros((h_out, w_out), np.float32)
    for img, weight in layers:
        acc += img * weight[..., None]
        total += weight
    out = acc / np.where(total > 0, total, 1)[..., None]
    return np.clip(np.floor(out + 0.5), 0, 255).astype(np.uint8)
