import numba
import numpy as np

from panorama.homography import apply_homography


def image_corners(shape: tuple[int, ...]) -> np.ndarray:
    h, w = shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)


def canvas_bounds(homographies: list[np.ndarray],
                  shapes: list[tuple[int, ...]]) -> tuple[np.ndarray, tuple[int, int]]:
    pts = np.vstack([apply_homography(H, image_corners(shape)) for H, shape in zip(homographies, shapes)])
    x_min, y_min = np.floor(pts.min(axis=0))
    x_max, y_max = np.ceil(pts.max(axis=0))
    T = np.array([[1, 0, -x_min],
                  [0, 1, -y_min],
                  [0, 0, 1]], np.float64)
    return T, (int(x_max - x_min) + 1, int(y_max - y_min) + 1)


def warp_numpy(img: np.ndarray, H: np.ndarray,
               out_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    w_out, h_out = out_size
    h, w = img.shape[:2]
    Hinv = np.linalg.inv(H)

    xs, ys = np.meshgrid(np.arange(w_out, dtype=np.float64), np.arange(h_out, dtype=np.float64))
    den = Hinv[2, 0] * xs + Hinv[2, 1] * ys + Hinv[2, 2]
    safe = np.where(np.abs(den) < 1e-12, 1e-12, den)
    sx = (Hinv[0, 0] * xs + Hinv[0, 1] * ys + Hinv[0, 2]) / safe
    sy = (Hinv[1, 0] * xs + Hinv[1, 1] * ys + Hinv[1, 2]) / safe

    mask = (den > 1e-12) & (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    sx = np.where(mask, sx, 0)
    sy = np.where(mask, sy, 0)

    x0 = np.floor(sx).astype(np.int64)
    y0 = np.floor(sy).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (sx - x0)[..., None]
    fy = (sy - y0)[..., None]

    src = img.astype(np.float64)
    top = src[y0, x0] * (1 - fx) + src[y0, x1] * fx
    bottom = src[y1, x0] * (1 - fx) + src[y1, x1] * fx
    out = top * (1 - fy) + bottom * fy
    out[~mask] = 0
    return np.clip(np.floor(out + 0.5), 0, 255).astype(np.uint8), mask


@numba.njit(parallel=True, cache=True)
def _warp_kernel(img, Hinv, h_out, w_out):
    h, w, c = img.shape
    out = np.zeros((h_out, w_out, c), np.uint8)
    mask = np.zeros((h_out, w_out), np.bool_)
    for y in numba.prange(h_out):
        for x in range(w_out):
            den = Hinv[2, 0] * x + Hinv[2, 1] * y + Hinv[2, 2]
            if den <= 1e-12:
                continue
            sx = (Hinv[0, 0] * x + Hinv[0, 1] * y + Hinv[0, 2]) / den
            sy = (Hinv[1, 0] * x + Hinv[1, 1] * y + Hinv[1, 2]) / den
            if sx < 0 or sx > w - 1 or sy < 0 or sy > h - 1:
                continue
            x0 = int(sx)
            y0 = int(sy)
            x1 = min(x0 + 1, w - 1)
            y1 = min(y0 + 1, h - 1)
            fx = sx - x0
            fy = sy - y0
            for k in range(c):
                top = img[y0, x0, k] * (1 - fx) + img[y0, x1, k] * fx
                bottom = img[y1, x0, k] * (1 - fx) + img[y1, x1, k] * fx
                v = top * (1 - fy) + bottom * fy + 0.5
                out[y, x, k] = min(int(v), 255)
            mask[y, x] = True
    return out, mask


def warp(img: np.ndarray, H: np.ndarray,
         out_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    w_out, h_out = out_size
    return _warp_kernel(np.ascontiguousarray(img), np.linalg.inv(H).astype(np.float64), h_out, w_out)


def place(img: np.ndarray, T: np.ndarray,
          out_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    w_out, h_out = out_size
    tx, ty = int(round(T[0, 2])), int(round(T[1, 2]))
    h, w = img.shape[:2]
    out = np.zeros((h_out, w_out, img.shape[2]), np.uint8)
    mask = np.zeros((h_out, w_out), bool)
    out[ty:ty + h, tx:tx + w] = img
    mask[ty:ty + h, tx:tx + w] = True
    return out, mask
