import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("model.keras")

st.set_page_config(page_title="AI Medical Image Classifier")

st.title("🩺 AI Medical Image Classifier")
st.write("Upload a Chest X-Ray image to detect Pneumonia")

uploaded_file = st.file_uploader(
    "Choose an X-Ray image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded X-Ray",
        use_container_width=True
    )

    img = image.resize((224, 224))

    img_array = np.array(img)

    if len(img_array.shape) == 2:
        img_array = np.stack((img_array,) * 3, axis=-1)

    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    st.subheader("Analysis Report")

    if prediction > 0.5:
        st.error("🫁 Pneumonia Detected")
        st.write(f"Confidence Score: {prediction:.2%}")
    else:
        st.success("✅ Normal Chest X-Ray")
        st.write(f"Confidence Score: {(1-prediction):.2%}")