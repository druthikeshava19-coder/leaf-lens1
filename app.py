
import streamlit as st
import tensorflow as tf
import numpy as np
import json

from PIL import Image, UnidentifiedImageError
from pathlib import Path

# --------------------------------
# Page configuration
# --------------------------------

st.set_page_config(
    page_title="Leaf Lens",
    page_icon="🌿",
    layout="centered"
)

MODEL_PATH = Path("leaf_lens_model.keras")
CLASS_PATH = Path("class_names.json")

IMAGE_SIZE = (160, 160)

# This is only a cautious warning threshold.
# It is NOT a validated unknown-plant detector.
LOW_CONFIDENCE_WARNING = 60.0


# --------------------------------
# Load AI model
# --------------------------------

@st.cache_resource
def load_leaf_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "leaf_lens_model.keras was not found."
        )

    if not CLASS_PATH.exists():
        raise FileNotFoundError(
            "class_names.json was not found."
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(CLASS_PATH, "r") as file:
        class_names = json.load(file)

    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            "Model and category list do not match."
        )

    return model, class_names


# --------------------------------
# Application heading
# --------------------------------

st.title("🌿 Leaf Lens")

st.subheader(
    "AI-Based Plant Disease Detection"
)

st.write(
    "Upload or capture a plant leaf photograph "
    "to receive an AI-based category prediction."
)

st.info(
    "Leaf Lens recognizes only the 38 categories "
    "included in its training dataset."
)

st.divider()


# --------------------------------
# Load model
# --------------------------------

try:

    model, class_names = load_leaf_model()

    st.success("AI model loaded successfully!")

except Exception as error:

    st.error("Unable to load the AI model.")

    st.code(str(error))

    st.stop()


# --------------------------------
# Image input
# --------------------------------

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


# --------------------------------
# Prediction
# --------------------------------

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
            resized_image = image.resize(
                IMAGE_SIZE,
                Image.Resampling.BILINEAR
            )

            # Convert image to NumPy array
            image_array = np.array(
                resized_image,
                dtype=np.float32
            )

            # Apply MobileNetV2 preprocessing
            # This matches the preprocessing used during training.
            image_array = (
                tf.keras.applications.mobilenet_v2
                .preprocess_input(image_array)
            )

            # Add batch dimension
            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            # Model prediction
            predictions = model.predict(
                image_array,
                verbose=0
            )[0]

            # Validate predictions
            if (
                len(predictions) != len(class_names)
                or not np.all(np.isfinite(predictions))
            ):
                raise ValueError(
                    "The model returned invalid predictions."
                )

            # Find highest prediction
            predicted_index = int(
                np.argmax(predictions)
            )

            predicted_class = class_names[
                predicted_index
            ]

            confidence = float(
                predictions[predicted_index] * 100
            )

            # Find top 3 predictions
            top_indices = np.argsort(
                predictions
            )[-3:][::-1]


        # --------------------------------
        # Display results
        # --------------------------------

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


        # --------------------------------
        # Low-confidence warning
        # --------------------------------

        if confidence < LOW_CONFIDENCE_WARNING:

            st.warning(
                "The model has low confidence in this "
                "prediction. The uploaded plant may be "
                "outside the supported categories, or "
                "the image may be unclear. Please do not "
                "treat this result as a reliable identification."
            )

        else:

            st.info(
                "This is the model's strongest category match. "
                "It does not confirm that the plant or disease "
                "has been correctly identified."
            )


        # --------------------------------
        # Top 3 predictions
        # --------------------------------

        st.subheader("Top 3 Possible Categories")

        for index in top_indices:

            category = (
                class_names[index]
                .replace("___", " — ")
                .replace("_", " ")
            )

            score = float(
                predictions[index] * 100
            )

            st.write(f"**{category}**")

            st.progress(
                min(max(score / 100, 0.0), 1.0)
            )

            st.caption(
                f"Model score: {score:.2f}%"
            )


        # --------------------------------
        # Important information
        # --------------------------------

        st.divider()

        st.subheader("⚠️ Important Information")

        st.info(
            "Leaf Lens is an educational AI project. "
            "It recognizes only its 38 trained categories. "
            "It may give incorrect predictions for unfamiliar "
            "plants, diseases, backgrounds, or image conditions. "
            "The confidence score is not a probability that "
            "the prediction is correct. A plant expert should "
            "confirm important disease concerns."
        )

    except (
        UnidentifiedImageError,
        OSError
    ):

        st.error(
            "The uploaded file could not be read as an image. "
            "Please select a valid JPG or PNG photograph."
        )

    except Exception as error:

        st.error(
            "Unable to process this image."
        )

        st.code(str(error))


else:

    st.info(
        "Please upload a leaf image or capture one "
        "using your camera to begin."
    )


# --------------------------------
# Footer
# --------------------------------

st.divider()

st.caption(
    "🌿 Leaf Lens | AI-Based Plant Disease Detection"
)
