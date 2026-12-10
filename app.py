import cv2
import numpy as np
import streamlit as st

from panorama import features, homography, loading, matching, viz


@st.cache_data
def load_image(data: bytes, max_side: int) -> tuple[np.ndarray, float]:
    img = loading.decode_image(data)
    return loading.resize_image(img, max_side=max_side)


@st.cache_data
def sift_features(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return features.detect_sift(img)


working_resolution = st.sidebar.slider(
    "Working resolution (long side, px)", min_value=500, max_value=2000, value=1000, step=100
)
ratio = st.sidebar.slider("Lowe's ratio", min_value=0.5, max_value=0.95, value=0.75, step=0.05)
use_cross_check = st.sidebar.checkbox("Cross-check matches", value=False)
ransac_threshold = st.sidebar.slider("RANSAC threshold (px)", min_value=1.0, max_value=10.0, value=3.0, step=0.5)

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

st.header("SIFT + KNN matching")
labels = [f"{i}: {name}" for i, name in enumerate(names)]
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

hB, wB = images[b].shape[:2]
warped = cv2.warpPerspective(images[a], H, (wB, hB))
overlay = cv2.addWeighted(images[b], 0.5, warped, 0.5, 0)
st.image(overlay, channels="BGR", caption="Image A warped onto image B, 50/50 blend")
