
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from pathlib import Path

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Leaf Lens",
    page_icon="🌿",
    layout="centered"
)

MODEL_PATH = Path("leaf_lens_model.keras")
CLASS_PATH = Path("class_names.json")

# -----------------------------
# Load AI model
# -----------------------------
@st.cache_resource
def load_leaf_model():
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(CLASS_PATH, "r") as file:
        class_names = json.load(file)

    if model.output_shape[-1] != len(class_names):
        raise ValueError("Model and category list do not match.")

    return model, class_names


# -----------------------------
# Application heading
# -----------------------------
st.title("🌿 Leaf Lens")
st.subheader("AI-Based Plant Disease Detection")

st.write(
    "Capture or upload a leaf image to get an AI-based "
    "prediction of its possible category."
)

st.divider()

# -----------------------------
# Load model
# -----------------------------
try:
    model, class_names = load_leaf_model()
    st.success("AI model loaded successfully!")

except Exception as error:
    st.error("Unable to load the AI model.")
    st.code(str(error))
    st.stop()

# -----------------------------
# Choose image input
# -----------------------------
st.header("📸 Select Leaf Image")

input_method = st.radio(
    "Choose how to provide your image:",
    ["Upload Image", "Use Camera"],
    horizontal=True
)

image_file = None

if input_method == "Upload Image":

    image_file = st.file_uploader(
        "Upload a leaf photograph",
        type=["jpg", "jpeg", "png"]
    )

else:

    image_file = st.camera_input(
        "Take a picture of your leaf"
    )

# -----------------------------
# Prediction
# -----------------------------
if image_file is not None:

    try:
        image = Image.open(image_file).convert("RGB")

        st.image(
            image,
            caption="Selected Leaf Image",
            use_container_width=True
        )

        with st.spinner("Analyzing your leaf image..."):

            # Resize image
            resized_image = image.resize((160, 160))

            # Convert image to array
            image_array = np.array(
                resized_image,
                dtype=np.float32
            )

            # Add batch dimension
            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            # Predict
            predictions = model.predict(
                image_array,
                verbose=0
            )[0]

            # Find highest prediction
            predicted_index = int(np.argmax(predictions))

            predicted_class = class_names[predicted_index]

            confidence = float(
                predictions[predicted_index] * 100
            )

        # -----------------------------
        # Display results
        # -----------------------------
        st.divider()
        st.header("🔍 Prediction Results")

        readable_name = (
            predicted_class
            .replace("___", " — ")
            .replace("_", " ")
        )

        st.subheader("Predicted Category")
        st.success(readable_name)

        st.metric(
            "Model confidence score",
            f"{confidence:.2f}%"
        )

        # Top 3 predictions
        st.subheader("Top 3 Possible Categories")

        top_indices = np.argsort(predictions)[-3:][::-1]

        for index in top_indices:

            category = (
                class_names[index]
                .replace("___", " — ")
                .replace("_", " ")
            )

            score = float(predictions[index] * 100)

            st.write(f"**{category}**")

            st.progress(
                min(max(score / 100, 0.0), 1.0)
            )

            st.caption(f"Model score: {score:.2f}%")

        st.info(
            "This is an educational AI prediction, not a "
            "confirmed plant disease diagnosis. The model "
            "recognizes only its 38 trained categories. "
            "Results may be inaccurate for unfamiliar plants, "
            "diseases, or image conditions."
        )

    except Exception as error:

        st.error("Unable to process this image.")
        st.code(str(error))

else:

    st.info(
        "Please upload a leaf image or capture one "
        "using your camera to begin."
    )

# -----------------------------
# Footer
# -----------------------------
st.divider()

st.caption(
    "🌿 Leaf Lens | AI-Based Plant Disease Detection"
)
