
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Latte Art Classifier",
    page_icon="☕",
    layout="centered"
)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/best_model.keras"
    )


try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

# ==========================================
# 3. PREDICTION FUNCTION
# ==========================================

def predict_image(image):

    # Convert image to RGB
    image = image.convert("RGB")

    # Resize image
    image = image.resize((224, 224))

    # Convert to NumPy array
    img_array = np.array(image, dtype=np.float32)

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array, verbose=0)[0][0]

    # Class probabilities
    heart_probability = 1 - float(prediction)
    rosetta_probability = float(prediction)

    if prediction >= 0.5:
        predicted_class = "Rosetta"
        confidence = rosetta_probability
    else:
        predicted_class = "Heart"
        confidence = heart_probability

    return (
        predicted_class,
        confidence,
        heart_probability,
        rosetta_probability
    )

# ==========================================
# 4. APPLICATION INTERFACE
# ==========================================

st.title("☕ Latte Art Classifier")

st.write(
    "Upload a coffee image and let our "
    "MobileNetV2 model classify its latte art!"
)

st.divider()

# Image uploader
uploaded_file = st.file_uploader(
    "Upload your latte art image",
    type=["jpg", "jpeg", "png"]
)

# ==========================================
# 5. DISPLAY IMAGE AND PREDICTION
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")

    st.image(
        image,
        caption="Your coffee image",
        width="stretch"
    )

    # Prediction button
    if st.button("Classify Latte Art", type="primary"):

        with st.spinner("Analyzing your coffee..."):

            predicted_class, confidence, heart_prob, rosetta_prob = (
                predict_image(image)
            )

        st.divider()

        st.subheader("Prediction Results")

        if predicted_class == "Heart":
            st.success("❤️ The model detected: HEART")
        else:
            st.success("🌿 The model detected: ROSETTA")

        st.metric(
            label="Prediction Confidence",
            value=f"{confidence * 100:.2f}%"
        )

        st.progress(float(confidence))

        # Display both class probabilities
        st.subheader("Class Probabilities")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "❤️ Heart",
                f"{heart_prob * 100:.2f}%"
            )

        with col2:
            st.metric(
                "🌿 Rosetta",
                f"{rosetta_prob * 100:.2f}%"
            )

        st.divider()

        st.caption(
            "Powered by TensorFlow and MobileNetV2. "
            "Confidence represents the model's predicted "
            "class probability, not a guarantee of correctness."
        )

else:
    st.info(
        "Please upload a coffee image to get started."
    )

# ==========================================
# 6. FOOTER
# ==========================================

st.divider()

st.caption(
    "Latte Art Classification Project | "
    "Deep Learning | MobileNetV2"
)
