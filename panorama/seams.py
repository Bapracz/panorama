from collections.abc import Iterable

import numba
import numpy as np

OUTSIDE_COST = 1e4


@numba.njit(cache=True)
def vertical_seam(cost: np.ndarray) -> np.ndarray:
    h, w = cost.shape
    acc = cost.astype(np.float64)
    for y in range(1, h):
        for x in range(w):
            best = acc[y - 1, x]
            if x > 0 and acc[y - 1, x - 1] < best:
                best = acc[y - 1, x - 1]
            if x < w - 1 and acc[y - 1, x + 1] < best:
                best = acc[y - 1, x + 1]
            acc[y, x] += best
    seam = np.empty(h, np.int64)
    seam[h - 1] = np.argmin(acc[h - 1])
    for y in range(h - 2, -1, -1):
        x = seam[y + 1]
        best_x = x
        if x > 0 and acc[y, x - 1] < acc[y, best_x]:
            best_x = x - 1
        if x < w - 1 and acc[y, x + 1] < acc[y, best_x]:
            best_x = x + 1
        seam[y] = best_x
    return seam


def centroid(mask: np.ndarray) -> np.ndarray:
    rows, cols = mask.sum(axis=1), mask.sum(axis=0)
    total = max(rows.sum(), 1)
    return np.array([cols @ np.arange(len(cols)), rows @ np.arange(len(rows))]) / total


def cut(img1: np.ndarray, mask1: np.ndarray, img2: np.ndarray, mask2: np.ndarray) -> np.ndarray:
    both = mask1 & mask2
    take2 = mask2 & ~mask1
    if not both.any():
        return take2

    ys, xs = np.nonzero(both.any(axis=1))[0], np.nonzero(both.any(axis=0))[0]
    box = (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1))
    diff = np.abs(img1[box].astype(np.int16) - img2[box]).sum(axis=2).astype(np.float32)
    cost = np.where(both[box], diff, OUTSIDE_COST)

    dx, dy = centroid(mask2) - centroid(mask1)
    vertical = abs(dx) >= abs(dy)
    if not vertical:
        cost = cost.T
    seam = vertical_seam(np.ascontiguousarray(cost))
    after = np.arange(cost.shape[1])[None, :] >= seam[:, None]
    if not vertical:
        after = after.T
    second_after = dx > 0 if vertical else dy > 0
    take2[box] |= both[box] & (after if second_after else ~after)
    return take2


def seam_labels(layers: Iterable[tuple[np.ndarray, np.ndarray]],
                out_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    w_out, h_out = out_size
    labels = np.full((h_out, w_out), -1, np.int16)
    composite = np.zeros((h_out, w_out, 3), np.uint8)
    for i, (img, mask) in enumerate(layers):
        take = cut(composite, labels >= 0, img, mask)
        labels[take] = i
        composite[take] = img[take]
    return labels, composite
