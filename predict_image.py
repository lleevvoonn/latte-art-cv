import tensorflow as tf
import numpy as np
import sys

# Load trained model
model = tf.keras.models.load_model(
    "models/latte_art_model.keras"
)

# Class names
class_names = ["heart", "rosetta"]

def predict_image(image_path):

    # Load and preprocess image
    img = tf.keras.utils.load_img(
        image_path,
        target_size=(224, 224)
    )

    img_array = tf.keras.utils.img_to_array(img)

    img_array = np.expand_dims(img_array, axis=0)

    # Make prediction
    prediction = model.predict(img_array, verbose=0)[0][0]

    # Determine class
    predicted_class = 1 if prediction >= 0.5 else 0

    confidence = (
        prediction if predicted_class == 1
        else 1 - prediction
    )

    print("\n===== LATTE ART PREDICTION =====")

    print(f"Image: {image_path}")

    print(f"Predicted class: {class_names[predicted_class]}")

    print(f"Confidence: {confidence * 100:.2f}%")

    print("================================\n")


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python predict_image.py image_path")
    else:
        predict_image(sys.argv[1])