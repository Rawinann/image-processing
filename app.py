import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

st.title("🖼️ Image Processing with Streamlit")

# Sidebar options
st.sidebar.header("⚙️ Image Processing Options")
use_camera = st.sidebar.checkbox("📷 Use webcam")
grayscale = st.sidebar.checkbox("🔘 Apply Grayscale")
binary = st.sidebar.checkbox("⬛ Apply Binary Threshold")
threshold_value = st.sidebar.slider("🧪 Binary Threshold", 0, 255, 127)

# Image uploader
uploaded_image = None
frame = None

if use_camera:
    picture = st.camera_input("Take a picture")
    if picture:
        uploaded_image = Image.open(picture)
else:
    uploaded_image = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

# Image Processing
if uploaded_image is not None:
    image = np.array(uploaded_image)
    gray_img = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Apply grayscale
    if grayscale:
        image_to_show = gray_img
    else:
        image_to_show = image

    # Apply binary threshold
    if binary:
        _, binary_img = cv2.threshold(gray_img, threshold_value, 255, cv2.THRESH_BINARY)
        image_to_show = binary_img

    # Display image
    st.subheader("🖼️ Processed Image")
    st.image(image_to_show, caption="Processed Image", use_container_width=True, clamp=True)

    # Show histogram
    st.subheader("📊 Image Histogram")
    fig, ax = plt.subplots()
    if len(image_to_show.shape) == 2:  # grayscale or binary
        ax.hist(image_to_show.ravel(), bins=256, range=(0, 256), color='black')
    else:
        colors = ('r', 'g', 'b')
        for i, color in enumerate(colors):
            ax.hist(image_to_show[:, :, i].ravel(), bins=256, range=(0, 256), color=color, alpha=0.5)
    ax.set_title("Histogram")
    st.pyplot(fig)