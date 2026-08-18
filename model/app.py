import os
import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CATEGORIES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMG_SIZE = 128

# Use v2 model if it exists, else fall back to the original
model_path = os.path.join(BASE_DIR, "waste_classifier_model_v2.h5")
if not os.path.exists(model_path):
    model_path = os.path.join(BASE_DIR, "waste_classifier_model.h5")

model = load_model(model_path)

st.title("♻️ Recyclable Waste Classifier")
st.write("Upload an image of a waste item and the model will classify it.")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img_array = np.array(image)
    img_resized = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE)) / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)

    prediction = model.predict(img_resized)
    class_idx = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    st.success(f"Predicted category: **{CATEGORIES[class_idx].upper()}**")
    st.write(f"Confidence: {confidence:.2f}%")

    st.subheader("Confidence per category")
    for i, cat in enumerate(CATEGORIES):
        st.write(f"{cat}: {prediction[0][i]*100:.2f}%")
        st.progress(float(prediction[0][i]))