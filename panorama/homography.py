import numpy as np


def normalize_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = pts.astype(np.float64)
    centroid = pts.mean(axis=0)
    mean_dist = np.linalg.norm(pts - centroid, axis=1).mean()
    s = np.sqrt(2) / mean_dist if mean_dist > 0 else 1.0
    T = np.array([[s, 0, -s * centroid[0]],
                  [0, s, -s * centroid[1]],
                  [0, 0, 1]])
    return apply_homography(T, pts), T


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts_h = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    w = pts_h[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return pts_h[:, :2] / w


def dlt_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    src_n, T1 = normalize_points(src)
    dst_n, T2 = normalize_points(dst)

    x, y = src_n[:, 0], src_n[:, 1]
    u, v = dst_n[:, 0], dst_n[:, 1]
    zeros, ones = np.zeros(len(x)), np.ones(len(x))
    rows_u = np.column_stack([-x, -y, -ones, zeros, zeros, zeros, u * x, u * y, u])
    rows_v = np.column_stack([zeros, zeros, zeros, -x, -y, -ones, v * x, v * y, v])
    A = np.vstack([rows_u, rows_v])

    _, _, Vt = np.linalg.svd(A)
    H_n = Vt[-1].reshape(3, 3)

    H = np.linalg.inv(T2) @ H_n @ T1
    return H / H[2, 2]


def reprojection_error(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    return np.linalg.norm(apply_homography(H, src) - dst, axis=1)


def ransac_homography(src: np.ndarray, dst: np.ndarray, threshold: float = 3.0,
                      max_iters: int = 2000, confidence: float = 0.995,
                      seed: int = 0) -> tuple[np.ndarray | None, np.ndarray]:
    n = len(src)
    if n < 4:
        return None, np.zeros(n, bool)

    rng = np.random.default_rng(seed)
    best_mask = np.zeros(n, bool)
    best_count = 0
    iters_needed = max_iters
    i = 0
    while i < iters_needed:
        i += 1
        idx = rng.choice(n, 4, replace=False)
        H = dlt_homography(src[idx], dst[idx])
        mask = reprojection_error(H, src, dst) < threshold
        count = int(mask.sum())
        if count > best_count:
            best_count, best_mask = count, mask
            w = count / n
            p_fail = 1 - w ** 4
            if p_fail <= 1e-12:
                iters_needed = i
            else:
                iters_needed = min(int(np.ceil(np.log(1 - confidence) / np.log(p_fail))), max_iters)

    if best_count < 4:
        return None, np.zeros(n, bool)

    H = dlt_homography(src[best_mask], dst[best_mask])
    mask = reprojection_error(H, src, dst) < threshold
    if mask.sum() >= 4:
        H = dlt_homography(src[mask], dst[mask])
        mask = reprojection_error(H, src, dst) < threshold
    return H, mask
