import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("model.keras")

image_path = "dataset/sample.jpg.jpeg"

img = tf.keras.preprocessing.image.load_img(
    image_path,
    target_size=(224, 224)
)

img_array = tf.keras.preprocessing.image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

prediction = model.predict(img_array)

print("Prediction Score:", prediction[0][0])

if prediction[0][0] > 0.5:
    print("PNEUMONIA")
else:
    print("NORMAL")