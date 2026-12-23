import time

import cv2
import numpy as np
import streamlit as st

from panorama import blending, exposure, features, harris, homography, layout, loading, matching, seams, viz, warping

MAX_CANVAS_PIXELS = 40_000_000
FEATURE_METHODS = ["SIFT", "Harris"]
TRANSFORMS = [(0, 1.0), (15, 1.0), (45, 1.0), (90, 1.0), (0, 0.7), (0, 0.5), (0, 1.5), (30, 0.7)]
STATS_PIXELS = 1_000_000


@st.cache_data
def load_image(data: bytes, max_side: int) -> tuple[np.ndarray, float]:
    img = loading.decode_image(data)
    return loading.resize_image(img, max_side=max_side)


@st.cache_data
def timed_features(img: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    pts, desc = features.detect_sift(img) if method == "SIFT" else harris.detect_harris(img)
    return pts, desc, time.perf_counter() - t0


def detect_features(img: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray]:
    return timed_features(img, method)[:2]


@st.cache_data
def match_pair(img1: np.ndarray, img2: np.ndarray, ratio: float, use_cross_check: bool,
               threshold: float, method: str) -> tuple[np.ndarray | None, int, int, float]:
    pts1, desc1 = detect_features(img1, method)
    pts2, desc2 = detect_features(img2, method)
    t0 = time.perf_counter()
    matches = matching.ratio_test(*matching.knn_match(desc1, desc2, k=2), ratio=ratio)
    if use_cross_check:
        matches = matching.cross_check(matches, desc1, desc2)
    H, inliers = homography.ransac_homography(pts1[matches[:, 0]].astype(np.float64),
                                              pts2[matches[:, 1]].astype(np.float64), threshold=threshold)
    return H, int(inliers.sum()), len(matches), time.perf_counter() - t0


@st.cache_data
def cv2_stitch(images: list[np.ndarray]) -> tuple[int, np.ndarray | None, float, list[int]]:
    stitcher = cv2.Stitcher.create(cv2.Stitcher_PANORAMA)
    t0 = time.perf_counter()
    status, pano = stitcher.stitch(images)
    elapsed = time.perf_counter() - t0
    if status != cv2.Stitcher_OK:
        return status, None, elapsed, []
    return status, pano, elapsed, [int(i) for i in np.ravel(stitcher.component())]


def warped_images(images, homographies, gains, size):
    for img, H, gain in zip(images, homographies, gains):
        warped, mask = warping.warp(img, H, size)
        yield exposure.apply_gain(warped, gain), mask


def feather_layers(images, homographies, gains, size):
    for (warped, mask), img, H in zip(warped_images(images, homographies, gains, size), images, homographies):
        yield warped, blending.feather_weights(H, img.shape, size, mask)


def multiband_layers(images, homographies, gains, size, seam_map):
    for k, (warped, mask) in enumerate(warped_images(images, homographies, gains, size)):
        yield warped, mask, seam_map == k


@st.cache_data
def robustness_rows(img: np.ndarray, ratio: float, tolerance: float = 3.0) -> list[dict]:
    h, w = img.shape[:2]
    centre = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]])
    rows = []
    for angle, scale in TRANSFORMS:
        a = np.radians(angle)
        R = np.array([[scale * np.cos(a), -scale * np.sin(a), 0], [scale * np.sin(a), scale * np.cos(a), 0], [0, 0, 1]])
        H = np.linalg.inv(centre) @ R @ centre
        T, size = warping.canvas_bounds([H], [img.shape])
        moved, _ = warping.warp(img, T @ H, size)
        row = {"Rotation": f"{angle}°", "Scale": scale}
        for method in FEATURE_METHODS:
            pts1, desc1 = detect_features(img, method)
            pts2, desc2 = detect_features(moved, method)
            matches = matching.ratio_test(*matching.knn_match(desc1, desc2, k=2), ratio=ratio)
            expected = homography.apply_homography(T @ H, pts1[matches[:, 0]].astype(np.float64))
            correct = int((np.linalg.norm(expected - pts2[matches[:, 1]], axis=1) < tolerance).sum())
            share = correct / len(matches) if len(matches) else 0.0
            row[f"{method}: correct matches"] = f"{correct} ({share:.0%})"
        rows.append(row)
    return rows


def exposure_gains(images, homographies, size):
    s = min(1.0, np.sqrt(STATS_PIXELS / (size[0] * size[1])))
    S = np.diag([s, s, 1.0])
    small_size = (max(1, int(size[0] * s)), max(1, int(size[1] * s)))
    small = [warping.warp(img, S @ H, small_size) for img, H in zip(images, homographies)]
    return exposure.overlap_stats([w for w, _ in small], [m for _, m in small])


def show_full_panorama(images: list[np.ndarray], labels: list[str]) -> dict | None:
    pairs = [(i, j) for i in range(len(images)) for j in range(i + 1, len(images))]
    results = {}
    progress = st.progress(0.0)
    for k, (i, j) in enumerate(pairs):
        progress.progress(k / len(pairs), text=f"Matching {labels[i]} with {labels[j]}")
        results[i, j] = match_pair(images[i], images[j], ratio, use_cross_check, ransac_threshold, feature_method)
    progress.empty()

    linked = {p: n for p, (H, n, total, _) in results.items() if H is not None and layout.is_reliable(n, total)}
    neighbours = layout.spanning_forest(len(images), linked)

    with st.expander("Image pairs"):
        st.dataframe([{"Pair": f"{labels[i]} – {labels[j]}", "Matches": total, "Inliers": n,
                       "Overlap found": (i, j) in linked, "Used in layout": j in neighbours[i]}
                      for (i, j), (_, n, total, _) in results.items()])

    if not linked:
        st.error("No overlapping images found.")
        return None

    auto = layout.choose_reference(neighbours)
    choice = st.selectbox("Reference image", [None, *range(len(images))],
                          format_func=lambda i: f"Auto ({labels[auto]})" if i is None else labels[i])
    reference = auto if choice is None else choice

    to_ref = layout.chain_homographies(neighbours, {p: results[p][0] for p in linked}, reference)
    used = [i for i in to_ref if layout.is_projectable(to_ref[i], images[i].shape)]
    unlinked = [labels[i] for i in range(len(images)) if i not in to_ref]
    too_wide = [labels[i] for i in sorted(to_ref) if i not in used]
    if unlinked:
        st.warning(f"Not connected to the reference image, skipped: {', '.join(unlinked)}")
    if too_wide:
        st.warning(f"Too far from the reference view for a flat panorama, skipped: {', '.join(too_wide)}")

    T, size = warping.canvas_bounds([to_ref[i] for i in used], [images[i].shape for i in used])
    if size[0] * size[1] > MAX_CANVAS_PIXELS:
        st.error(f"Canvas would be {size[0]}×{size[1]} px. Lower the working resolution or use fewer images.")
        return None

    used_images = [images[i] for i in used]
    used_homographies = [T @ to_ref[i] for i in used]
    t_exposure = time.perf_counter()
    counts, means = exposure_gains(used_images, used_homographies, size)
    gains = exposure.solve_gains(counts, means, sigma_g=gain_prior) if use_exposure else np.ones((len(used), 3))
    t_exposure = time.perf_counter() - t_exposure

    with st.expander("Exposure gains"):
        no_gains = np.ones((len(used), 3))
        e1, e2 = st.columns(2)
        e1.metric("Mean overlap difference, uncorrected", f"{exposure.overlap_error(counts, means, no_gains):.2f}")
        e2.metric("With these gains", f"{exposure.overlap_error(counts, means, gains):.2f}")
        st.dataframe([{"Image": labels[i], "Blue": round(g[0], 3), "Green": round(g[1], 3), "Red": round(g[2], 3)}
                      for i, g in zip(used, gains)])

    t0 = time.perf_counter()
    if blend_mode == "Feather":
        result = blending.feather_blend(feather_layers(used_images, used_homographies, gains, size), size)
    else:
        seam_map, result = seams.seam_labels(warped_images(used_images, used_homographies, gains, size), size)
        if blend_mode == "Seam + Laplacian":
            result = blending.multiband_blend(
                multiband_layers(used_images, used_homographies, gains, size, seam_map), size, pyramid_levels)
    elapsed = time.perf_counter() - t0

    st.image(result, channels="BGR",
             caption=f"{len(used)} of {len(images)} images, {size[0]}×{size[1]}, reference {labels[reference]}, "
                     f"{blend_mode.lower()} in {elapsed:.1f} s")

    if blend_mode != "Feather":
        with st.expander("Seams"):
            c1, c2 = st.columns(2)
            c1.image(viz.color_labels(seam_map), caption="Which image each pixel comes from")
            c2.image(viz.draw_seams(result, seam_map), channels="BGR", caption="Seams in red")

    detection = sum(timed_features(img, feature_method)[2] for img in images)
    total = detection + sum(r[3] for r in results.values()) + t_exposure + elapsed
    return {"image": result, "seconds": total, "used": [labels[i] for i in sorted(used)]}


def show_stitcher_comparison(images: list[np.ndarray], labels: list[str], own: dict | None) -> None:
    status, pano, seconds, used = cv2_stitch(images)
    errors = {cv2.Stitcher_ERR_NEED_MORE_IMGS: "not enough overlapping images",
              cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "homography estimation failed",
              cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "camera parameter adjustment failed"}

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Own")
        if own is None:
            st.info("The own pipeline produced no panorama.")
        else:
            st.image(own["image"], channels="BGR")
    with c2:
        st.subheader("cv2.Stitcher")
        if pano is None:
            st.error(f"cv2.Stitcher failed: {errors.get(status, f'status {status}')}.")
        else:
            st.image(pano, channels="BGR")

    def describe(result, seconds, used):
        if result is None:
            return {"Size": "–", "Time": f"{seconds:.1f} s", "Images used": "–"}
        h, w = result.shape[:2]
        return {"Size": f"{w}×{h}", "Time": f"{seconds:.1f} s", "Images used": f"{len(used)} of {len(images)}: " + ", ".join(used)}

    rows = [{"Pipeline": "Own", **describe(own and own["image"], own["seconds"] if own else 0.0, own["used"] if own else [])},
            {"Pipeline": "cv2.Stitcher", **describe(pano, seconds, [labels[i] for i in used])}]
    st.dataframe(rows)


working_resolution = st.sidebar.slider(
    "Working resolution (long side, px)", min_value=500, max_value=2000, value=1000, step=100
)
ratio = st.sidebar.slider("Lowe's ratio", min_value=0.5, max_value=0.95, value=0.75, step=0.05)
feature_method = st.sidebar.radio("Features", FEATURE_METHODS, format_func=lambda m: "Harris + patches (own)" if m == "Harris" else m)
use_cross_check = st.sidebar.checkbox("Cross-check matches", value=False)
use_exposure = st.sidebar.checkbox("Exposure correction", value=True)
gain_prior = st.sidebar.slider("Gain prior σg (lower = gains stay closer to 1)", min_value=0.05, max_value=1.0,
                               value=0.3, step=0.05)
ransac_threshold = st.sidebar.slider("RANSAC threshold (px)", min_value=1.0, max_value=10.0, value=3.0, step=0.5)
blend_mode = st.sidebar.radio("Blending", ["Seam + Laplacian", "Seam only", "Feather"])
pyramid_levels = st.sidebar.slider("Pyramid levels", min_value=1, max_value=8, value=5)

uploaded_files = st.file_uploader("Upload images", accept_multiple_files=True, type=["jpg", "jpeg", "png"])

if len(uploaded_files) < 2:
    st.warning("Please upload at least 2 images.")
    st.stop()

st.success(f"{len(uploaded_files)} images uploaded successfully!")

images = []
scales = []
names = []
for uploaded_file in uploaded_files:
    try:
        img, scale = load_image(uploaded_file.getvalue(), working_resolution)
    except ValueError:
        st.error(f"Could not read {uploaded_file.name}, skipping it.")
        continue
    images.append(img)
    scales.append(scale)
    names.append(uploaded_file.name)

if len(images) < 2:
    st.warning("Need at least 2 readable images.")
    st.stop()

st.header("Images")
cols = st.columns(min(len(images), 4))
for i, img in enumerate(images):
    h, w = img.shape[:2]
    with cols[i % len(cols)]:
        st.image(img, channels="BGR", caption=f"{names[i]}: {w}×{h}, scale {scales[i]:.2f}")

labels = [f"{i}: {name}" for i, name in enumerate(names)]

st.header("Panorama")
own_panorama = show_full_panorama(images, labels)

st.header("Comparison with cv2.Stitcher")
if st.checkbox("Run cv2.Stitcher on the same images"):
    show_stitcher_comparison(images, labels, own_panorama)

st.header(f"Pair details: {feature_method} + KNN matching")
c1, c2 = st.columns(2)
a = c1.selectbox("Image A", range(len(images)), index=0, format_func=lambda i: labels[i])
b = c2.selectbox("Image B", range(len(images)), index=1, format_func=lambda i: labels[i])

if a == b:
    st.info("Pick two different images.")
    st.stop()

pts1, desc1 = detect_features(images[a], feature_method)
pts2, desc2 = detect_features(images[b], feature_method)

indices, distances = matching.knn_match(desc1, desc2, k=2)
matches = matching.ratio_test(indices, distances, ratio=ratio)
if use_cross_check:
    matches = matching.cross_check(matches, desc1, desc2)

ref = set()
if len(desc1) > 0 and len(desc2) >= 2:
    bf = cv2.BFMatcher(cv2.NORM_L2)
    for m, n in bf.knnMatch(desc1, desc2, k=2):
        if m.distance < ratio * n.distance:
            ref.add((m.queryIdx, m.trainIdx))
own = set(map(tuple, matches.tolist()))

m1, m2, m3, m4 = st.columns(4)
m1.metric("Keypoints A / B", f"{len(pts1)} / {len(pts2)}")
m2.metric("Own matches", len(own))
m3.metric("OpenCV matches", len(ref))
m4.metric("In both", len(own & ref))
if use_cross_check:
    st.caption("Cross-check is on: own matches are a subset of the ratio-test matches, so they will be fewer than OpenCV's.")

st.image(viz.draw_matches(images[a], pts1, images[b], pts2, matches), channels="BGR")

with st.expander("SIFT vs Harris"):
    comparison = []
    for method in FEATURE_METHODS:
        pts_a, _, elapsed = timed_features(images[a], method)
        n1, n2 = len(pts_a), len(detect_features(images[b], method)[0])
        _, n_inliers, n_matches, _ = match_pair(images[a], images[b], ratio, use_cross_check, ransac_threshold, method)
        comparison.append({"Features": method, "Keypoints A / B": f"{n1} / {n2}", "Detection A": f"{elapsed * 1000:.0f} ms",
                           "Matches": n_matches, "Inliers": n_inliers,
                           "Inlier share": f"{n_inliers / n_matches:.0%}" if n_matches else "–"})
    st.dataframe(comparison)
    if st.checkbox("Run rotation and scale test on image A"):
        st.dataframe(robustness_rows(images[a], ratio))
        st.caption("A is compared with rotated and scaled copies of itself. A match is correct if it lands "
                   "within 3 px of where the known transform puts the point.")

st.header("Homography (DLT + RANSAC)")
src = pts1[matches[:, 0]].astype(np.float64)
dst = pts2[matches[:, 1]].astype(np.float64)

H, inliers = homography.ransac_homography(src, dst, threshold=ransac_threshold)
if H is None:
    st.error("Not enough matches to estimate a homography.")
    st.stop()

H_ref, ref_mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_threshold)

hA, wA = images[a].shape[:2]
corners = np.array([[0, 0], [wA, 0], [wA, hA], [0, hA]], np.float64)
own_corners = homography.apply_homography(H, corners)

r1, r2, r3 = st.columns(3)
r1.metric("Own inliers", f"{int(inliers.sum())} / {len(matches)}")
if H_ref is not None:
    ref_corners = homography.apply_homography(H_ref, corners)
    r2.metric("OpenCV inliers", f"{int(ref_mask.sum())} / {len(matches)}")
    r3.metric("Max corner difference", f"{np.abs(own_corners - ref_corners).max():.2f} px")
else:
    r2.metric("OpenCV inliers", "failed")

st.image(viz.draw_matches(images[a], pts1, images[b], pts2, matches, inlier_mask=inliers),
         channels="BGR", caption="Green: RANSAC inliers, red: outliers")

if not layout.is_reliable(int(inliers.sum()), len(matches)):
    st.info("Too few inliers: A and B probably do not overlap, so warping is skipped.")
    st.stop()

st.header("Warping")
T, size = warping.canvas_bounds([H, np.eye(3)], [images[a].shape, images[b].shape])
if size[0] * size[1] > MAX_CANVAS_PIXELS:
    st.error(f"Canvas would be {size[0]}×{size[1]} px, the homography is probably degenerate.")
    st.stop()
TH = T @ H

t0 = time.perf_counter()
warped_np, mask_np = warping.warp_numpy(images[a], TH, size)
t1 = time.perf_counter()
warped, mask = warping.warp(images[a], TH, size)
t2 = time.perf_counter()
warped_cv = cv2.warpPerspective(images[a], TH, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
t3 = time.perf_counter()

w1, w2, w3, w4 = st.columns(4)
w1.metric("NumPy", f"{(t1 - t0) * 1000:.0f} ms")
w2.metric("numba", f"{(t2 - t1) * 1000:.0f} ms")
w3.metric("cv2", f"{(t3 - t2) * 1000:.0f} ms")
w4.metric("NumPy = numba", "yes" if np.array_equal(warped_np, warped) and np.array_equal(mask_np, mask) else "no")

st.header("Panorama of A and B")
placed, mask_b = warping.place(images[b], T, size)
weight_a = blending.feather_weights(TH, images[a].shape, size, mask)
weight_b = blending.feather_weights(T, images[b].shape, size, mask_b)
panorama = blending.feather_blend([(warped, weight_a), (placed, weight_b)], size)

st.image(panorama, channels="BGR", caption=f"A + B, feathered, {size[0]}×{size[1]}")

with st.expander("Feathering details"):
    total = weight_a + weight_b
    share_a = weight_a / np.where(total > 0, total, 1)
    both = mask & mask_b
    average = np.where(mask[..., None], warped, placed)
    average[both] = ((warped[both].astype(np.uint16) + placed[both]) // 2).astype(np.uint8)
    c1, c2 = st.columns(2)
    c1.image((share_a * 255).astype(np.uint8), caption="Share of A: white = only A, black = only B or empty")
    c2.image(average, channels="BGR", caption="Plain 50/50 average, for comparison")
