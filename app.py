import time

import cv2
import numpy as np
import streamlit as st

from panorama import blending, exposure, features, homography, layout, loading, matching, seams, viz, warping

MAX_CANVAS_PIXELS = 40_000_000
STATS_PIXELS = 1_000_000


@st.cache_data
def load_image(data: bytes, max_side: int) -> tuple[np.ndarray, float]:
    img = loading.decode_image(data)
    return loading.resize_image(img, max_side=max_side)


@st.cache_data
def sift_features(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return features.detect_sift(img)


@st.cache_data
def match_pair(img1: np.ndarray, img2: np.ndarray, ratio: float, use_cross_check: bool,
               threshold: float) -> tuple[np.ndarray | None, int, int]:
    pts1, desc1 = sift_features(img1)
    pts2, desc2 = sift_features(img2)
    matches = matching.ratio_test(*matching.knn_match(desc1, desc2, k=2), ratio=ratio)
    if use_cross_check:
        matches = matching.cross_check(matches, desc1, desc2)
    H, inliers = homography.ransac_homography(pts1[matches[:, 0]].astype(np.float64),
                                              pts2[matches[:, 1]].astype(np.float64), threshold=threshold)
    return H, int(inliers.sum()), len(matches)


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


def exposure_gains(images, homographies, size):
    s = min(1.0, np.sqrt(STATS_PIXELS / (size[0] * size[1])))
    S = np.diag([s, s, 1.0])
    small_size = (max(1, int(size[0] * s)), max(1, int(size[1] * s)))
    small = [warping.warp(img, S @ H, small_size) for img, H in zip(images, homographies)]
    return exposure.overlap_stats([w for w, _ in small], [m for _, m in small])


def show_full_panorama(images: list[np.ndarray], labels: list[str]) -> None:
    pairs = [(i, j) for i in range(len(images)) for j in range(i + 1, len(images))]
    results = {}
    progress = st.progress(0.0)
    for k, (i, j) in enumerate(pairs):
        progress.progress(k / len(pairs), text=f"Matching {labels[i]} with {labels[j]}")
        results[i, j] = match_pair(images[i], images[j], ratio, use_cross_check, ransac_threshold)
    progress.empty()

    linked = {p: n for p, (H, n, total) in results.items() if H is not None and layout.is_reliable(n, total)}
    neighbours = layout.spanning_forest(len(images), linked)

    with st.expander("Image pairs"):
        st.dataframe([{"Pair": f"{labels[i]} – {labels[j]}", "Matches": total, "Inliers": n,
                       "Overlap found": (i, j) in linked, "Used in layout": j in neighbours[i]}
                      for (i, j), (_, n, total) in results.items()])

    if not linked:
        st.error("No overlapping images found.")
        return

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
        return

    used_images = [images[i] for i in used]
    used_homographies = [T @ to_ref[i] for i in used]
    counts, means = exposure_gains(used_images, used_homographies, size)
    gains = exposure.solve_gains(counts, means, sigma_g=gain_prior) if use_exposure else np.ones((len(used), 3))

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


working_resolution = st.sidebar.slider(
    "Working resolution (long side, px)", min_value=500, max_value=2000, value=1000, step=100
)
ratio = st.sidebar.slider("Lowe's ratio", min_value=0.5, max_value=0.95, value=0.75, step=0.05)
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
show_full_panorama(images, labels)

st.header("Pair details: SIFT + KNN matching")
c1, c2 = st.columns(2)
a = c1.selectbox("Image A", range(len(images)), index=0, format_func=lambda i: labels[i])
b = c2.selectbox("Image B", range(len(images)), index=1, format_func=lambda i: labels[i])

if a == b:
    st.info("Pick two different images.")
    st.stop()

pts1, desc1 = sift_features(images[a])
pts2, desc2 = sift_features(images[b])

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
