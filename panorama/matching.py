import numpy as np


def distance_matrix(desc1: np.ndarray, desc2: np.ndarray) -> np.ndarray:
    sq1 = (desc1 ** 2).sum(axis=1)[:, None]
    sq2 = (desc2 ** 2).sum(axis=1)[None, :]
    d2 = sq1 + sq2 - 2 * desc1 @ desc2.T
    return np.sqrt(np.maximum(d2, 0))


def knn_match(desc1: np.ndarray, desc2: np.ndarray, k: int = 2) -> tuple[np.ndarray, np.ndarray]:
    if len(desc1) == 0 or len(desc2) < k:
        return np.zeros((len(desc1), 0), np.int64), np.zeros((len(desc1), 0), np.float32)
    d = distance_matrix(desc1, desc2)
    if k < d.shape[1]:
        idx = np.argpartition(d, k, axis=1)[:, :k]
    else:
        idx = np.tile(np.arange(d.shape[1]), (d.shape[0], 1))
    dist = np.take_along_axis(d, idx, axis=1)
    order = np.argsort(dist, axis=1)
    return np.take_along_axis(idx, order, axis=1), np.take_along_axis(dist, order, axis=1)


def ratio_test(indices: np.ndarray, distances: np.ndarray, ratio: float = 0.75) -> np.ndarray:
    if indices.shape[1] < 2:
        return np.zeros((0, 2), np.int64)
    mask = distances[:, 0] < ratio * distances[:, 1]
    return np.column_stack([np.nonzero(mask)[0], indices[mask, 0]])


def cross_check(matches: np.ndarray, desc1: np.ndarray, desc2: np.ndarray) -> np.ndarray:
    if len(matches) == 0:
        return matches
    d = distance_matrix(desc1, desc2)
    best_back = np.argmin(d, axis=0)
    keep = best_back[matches[:, 1]] == matches[:, 0]
    return matches[keep]
