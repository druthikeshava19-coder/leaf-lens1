
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

st.set_page_config(
    page_title="Leaf Lens",
    page_icon="🌿",
    layout="centered"
)

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("leaf_lens_model.keras")

    with open("class_names.json", "r") as f:
        class_names = json.load(f)

    if model.output_shape[-1] != len(class_names):
        raise ValueError("Model and class labels do not match.")

    return model, class_names


st.title("🌿 Leaf Lens")
st.subheader("Plant Disease Detection")
st.write("Upload a leaf image or take a photo using your camera.")

try:
    model, class_names = load_model()
except Exception as e:
    st.error(f"Could not load the AI model: {e}")
    st.stop()


st.subheader("Choose how to add your leaf image")

tab1, tab2 = st.tabs(["📁 Upload Image", "📷 Take Photo"])

with tab1:
    uploaded_image = st.file_uploader(
        "Choose a leaf image",
        type=["jpg", "jpeg", "png"],
        key="upload_image"
    )

with tab2:
    camera_image = st.camera_input(
        "Take a photo of a plant leaf",
        key="camera_photo"
    )

image_source = uploaded_image if uploaded_image is not None else camera_image

if image_source is not None:
    try:
        image = Image.open(image_source).convert("RGB")

        st.image(
            image,
            caption="Selected Leaf Image",
            use_container_width=True
        )

        resized_image = image.resize((160, 160))
        image_array = np.array(resized_image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        with st.spinner("Analyzing leaf..."):
            predictions = model.predict(image_array, verbose=0)[0]

        top_indices = np.argsort(predictions)[::-1][:3]

        st.success("Analysis complete!")
        st.subheader("Top matching categories")

        for index in top_indices:
            disease_name = class_names[index].replace(
                "___", " — "
            ).replace("_", " ")

            confidence = float(predictions[index]) * 100

            st.write(f"**{disease_name}**")
            st.progress(float(predictions[index]))
            st.write(f"Score: {confidence:.2f}%")

        st.info(
            "These are AI-generated category matches, not confirmed diagnoses. "
            "The model supports only its 38 trained categories and may make mistakes."
        )

    except Exception as e:
        st.error(f"Image analysis failed: {e}")

st.divider()
st.caption("🌱 Leaf Lens — AI-assisted plant health screening")
