import streamlit as st
from PIL import Image
import numpy as np
import cv2

# Page configuration
st.set_page_config(
    page_title="Leaf Lens",
    page_icon="🌿",
    layout="centered"
)

# Application title
st.title("🌿 Leaf Lens")
st.subheader("Plant Disease Detection")

st.write(
    "Welcome to Leaf Lens! "
    "Capture or upload a leaf image."
)

# Camera section
st.header("📸 Capture Leaf Image")

photo = st.camera_input(
    "Take a picture of your leaf"
)

# Process captured image
if photo is not None:

    st.success("Image captured successfully!")

    # Read image
    image = Image.open(photo).convert("RGB")

    st.image(
        image,
        caption="Original Leaf Image",
        width=350
    )

    # Resize image
    image = image.resize((128, 128))

    # Convert into array
    image_array = np.array(image)

    # Display processed image
    st.subheader("Processed Leaf Image")

    st.image(
        image,
        caption="Resized Leaf Image"
    )

    # Display image dimensions
    st.write(
        "Image shape:",
        image_array.shape
    )

    st.success("Image processing completed!")

# Upload section
st.header("📁 Upload Leaf Image")

uploaded = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded is not None:

    uploaded_image = Image.open(
        uploaded
    ).convert("RGB")

    st.image(
        uploaded_image,
        caption="Uploaded Leaf Image",
        width=350
    )

    st.success("Image uploaded successfully!")

    # Resize uploaded image
    resized = uploaded_image.resize((128, 128))

    uploaded_array = np.array(resized)

    st.write(
        "Uploaded image shape:",
        uploaded_array.shape
    )