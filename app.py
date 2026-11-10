import streamlit as st

uploaded_files = st.file_uploader("Upload images", accept_multiple_files=True, type=["jpg", "jpeg", "png"])

if len(uploaded_files) < 2:
    st.warning("Please upload at least 2 images.")
else:
    st.success(f"{len(uploaded_files)} images uploaded successfully!")
    