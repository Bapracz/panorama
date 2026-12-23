import numpy as np

PATCH = 8
SPACING = 5


def gaussian_blur(x: np.ndarray, sigma: float) -> np.ndarray:
    r = int(np.ceil(3 * sigma))
    t = np.arange(-r, r + 1)
    k = np.exp(-t ** 2 / (2 * sigma ** 2))
    k = (k / k.sum()).astype(np.float32)
    for axis in (0, 1):
        x = np.moveaxis(x, axis, 0)
        n = len(x)
        p = np.concatenate([np.repeat(x[:1], r, axis=0), x, np.repeat(x[-1:], r, axis=0)])
        out = np.zeros_like(x, dtype=np.float32)
        for i, weight in enumerate(k):
            out += weight * p[i:i + n]
        x = np.moveaxis(out, 0, axis)
    return x


def gradients(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = np.zeros_like(x)
    gy = np.zeros_like(x)
    gx[:, 1:-1] = (x[:, 2:] - x[:, :-2]) / 2
    gy[1:-1] = (x[2:] - x[:-2]) / 2
    return gx, gy


def harris_response(gray: np.ndarray, sigma_d: float = 1.0, sigma_i: float = 1.5,
                    k: float = 0.04) -> np.ndarray:
    gx, gy = gradients(gaussian_blur(gray, sigma_d))
    sxx = gaussian_blur(gx * gx, sigma_i)
    syy = gaussian_blur(gy * gy, sigma_i)
    sxy = gaussian_blur(gx * gy, sigma_i)
    return sxx * syy - sxy ** 2 - k * (sxx + syy) ** 2


def local_maxima(r: np.ndarray, border: int, rel_threshold: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    h, w = r.shape
    centre = r[1:-1, 1:-1]
    is_max = centre > rel_threshold * r.max()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                is_max &= centre >= r[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
    ys, xs = np.nonzero(is_max)
    ys, xs = ys + 1, xs + 1
    inside = (xs >= border) & (xs < w - border) & (ys >= border) & (ys < h - border)
    return ys[inside], xs[inside]


def subpixel(r: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    def offset(minus, centre, plus):
        den = minus - 2 * centre + plus
        return np.clip(np.where(den < 0, 0.5 * (minus - plus) / np.where(den < 0, den, -1), 0), -0.5, 0.5)

    c = r[ys, xs]
    dx = offset(r[ys, xs - 1], c, r[ys, xs + 1])
    dy = offset(r[ys - 1, xs], c, r[ys + 1, xs])
    return np.column_stack([xs + dx, ys + dy])


def anms(pts: np.ndarray, strength: np.ndarray, n: int, c_robust: float = 0.9,
         max_candidates: int = 5000) -> np.ndarray:
    order = np.argsort(-strength)[:max_candidates]
    pts, strength = pts[order], strength[order]
    radius = np.full(len(pts), np.inf)
    for start in range(0, len(pts), 1000):
        stop = min(start + 1000, len(pts))
        d2 = ((pts[start:stop, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
        stronger = c_robust * strength[None, :] > strength[start:stop, None]
        radius[start:stop] = np.where(stronger, d2, np.inf).min(axis=1)
    return order[np.argsort(-radius, kind="stable")[:n]]


def bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx, fy = x - x0, y - y0
    top = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    bottom = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


def describe(level: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx, gy = gradients(gaussian_blur(level, 4.5))
    xi, yi = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    angle = np.arctan2(gy[yi, xi], gx[yi, xi])

    offsets = (np.arange(PATCH) - (PATCH - 1) / 2) * SPACING
    u, v = np.meshgrid(offsets, offsets)
    u, v = u.ravel()[None, :], v.ravel()[None, :]
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
    x = pts[:, :1] + u * cos - v * sin
    y = pts[:, 1:] + u * sin + v * cos

    desc = bilinear(gaussian_blur(level, SPACING / 2), x, y)
    desc -= desc.mean(axis=1, keepdims=True)
    std = desc.std(axis=1, keepdims=True)
    keep = std[:, 0] > 1e-6
    return desc[keep] / std[keep], keep


def resize(gray: np.ndarray, factor: float) -> np.ndarray:
    if factor == 1:
        return gray
    h, w = int(gray.shape[0] / factor), int(gray.shape[1] / factor)
    smooth = gaussian_blur(gray, 0.5 * np.sqrt(factor ** 2 - 1))
    y = np.minimum(np.arange(h) * factor, gray.shape[0] - 1.001)
    x = np.minimum(np.arange(w) * factor, gray.shape[1] - 1.001)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return bilinear(smooth, xx, yy).astype(np.float32)


def detect_harris(img: np.ndarray, n_features: int = 1500, levels: int = 5,
                  step: float = np.sqrt(2)) -> tuple[np.ndarray, np.ndarray]:
    gray = (img[..., 0] * 0.114 + img[..., 1] * 0.587 + img[..., 2] * 0.299).astype(np.float32) / 255
    border = int(np.ceil((PATCH - 1) / 2 * SPACING * np.sqrt(2))) + 2
    factors = step ** np.arange(levels)
    shares = factors ** -2.0
    shares /= shares.sum()

    all_pts, all_desc = [], []
    for l, factor in enumerate(factors):
        level = resize(gray, factor)
        if min(level.shape) <= 2 * border + 2:
            break
        r = harris_response(level)
        ys, xs = local_maxima(r, border)
        if len(ys) > 0:
            pts = subpixel(r, ys, xs)
            keep = anms(pts, r[ys, xs], max(1, int(round(n_features * shares[l]))))
            desc, ok = describe(level, pts[keep])
            all_pts.append(pts[keep][ok] * factor)
            all_desc.append(desc)

    if not all_pts:
        return np.zeros((0, 2), np.float32), np.zeros((0, PATCH * PATCH), np.float32)
    return np.vstack(all_pts).astype(np.float32), np.vstack(all_desc).astype(np.float32)
