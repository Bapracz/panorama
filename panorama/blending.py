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


def blur_axis(x: np.ndarray, axis: int) -> np.ndarray:
    x = np.moveaxis(x.astype(np.float32, copy=False), axis, 0)
    p = np.concatenate([x[:1], x[:1], x, x[-1:], x[-1:]])
    out = (p[:-4] + p[4:] + 4 * (p[1:-3] + p[3:-1]) + 6 * p[2:-2]) / 16
    return np.moveaxis(out, 0, axis)


def downsample(x: np.ndarray) -> np.ndarray:
    return blur_axis(blur_axis(x, 0)[::2], 1)[:, ::2]


def upsample_axis(x: np.ndarray, n: int, axis: int) -> np.ndarray:
    x = np.moveaxis(x, axis, 0)
    up = np.zeros((n,) + x.shape[1:], np.float32)
    up[::2] = x
    ones = np.zeros(n, np.float32)
    ones[::2] = 1
    spread = blur_axis(ones, 0).reshape((n,) + (1,) * (x.ndim - 1))
    return np.moveaxis(blur_axis(up, 0) / spread, 0, axis)


def upsample(x: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    return upsample_axis(upsample_axis(x, shape[0], 0), shape[1], 1)


def gaussian_pyramid(x: np.ndarray, levels: int) -> list[np.ndarray]:
    pyramid = [x.astype(np.float32)]
    for _ in range(levels - 1):
        pyramid.append(downsample(pyramid[-1]))
    return pyramid


def laplacian_pyramid(img: np.ndarray, mask: np.ndarray, levels: int) -> list[np.ndarray]:
    masked = gaussian_pyramid(img * mask[..., None], levels)
    coverage = gaussian_pyramid(mask, levels)
    smooth = [m / np.where(c > 1e-6, c, 1)[..., None] for m, c in zip(masked, coverage)]
    return [smooth[k] - upsample(smooth[k + 1], smooth[k].shape) for k in range(levels - 1)] + [smooth[-1]]


def max_levels(out_size: tuple[int, int], smallest: int = 8) -> int:
    return max(1, int(np.log2(min(out_size) / smallest)) + 1)


def crop_range(mask_any: np.ndarray, margin: int, step: int) -> slice:
    idx = np.nonzero(mask_any)[0]
    start = max(0, (idx[0] - margin) // step * step)
    stop = min(len(mask_any), -(-(idx[-1] + 1 + margin) // step) * step)
    return slice(start, stop)


def multiband_blend(layers: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]],
                    out_size: tuple[int, int], levels: int) -> np.ndarray:
    levels = min(levels, max_levels(out_size))
    step = 2 ** (levels - 1)
    shapes = [(out_size[1], out_size[0])]
    for _ in range(levels - 1):
        shapes.append(((shapes[-1][0] + 1) // 2, (shapes[-1][1] + 1) // 2))
    acc = [np.zeros(shape + (3,), np.float32) for shape in shapes]
    total = [np.zeros(shape, np.float32) for shape in shapes]
    covered = np.zeros(shapes[0], bool)

    for img, mask, label in layers:
        covered |= mask
        if not label.any():
            continue
        rows = crop_range(mask.any(axis=1), 4 * step, step)
        cols = crop_range(mask.any(axis=0), 4 * step, step)
        bands = laplacian_pyramid(img[rows, cols], mask[rows, cols].astype(np.float32), levels)
        weights = gaussian_pyramid(label[rows, cols], levels)
        for k in range(levels):
            h, w = weights[k].shape
            y, x = rows.start >> k, cols.start >> k
            acc[k][y:y + h, x:x + w] += bands[k] * weights[k][..., None]
            total[k][y:y + h, x:x + w] += weights[k]

    out = acc[-1] / np.where(total[-1] > 1e-6, total[-1], 1)[..., None]
    for k in range(levels - 2, -1, -1):
        out = upsample(out, shapes[k]) + acc[k] / np.where(total[k] > 1e-6, total[k], 1)[..., None]
    out[~covered] = 0
    return np.clip(np.floor(out + 0.5), 0, 255).astype(np.uint8)
