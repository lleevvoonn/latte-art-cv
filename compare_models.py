
import tensorflow as tf
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# Configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

TEST_DIR = Path("data/raw/latte-art/latte-art/test")

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["heart", "rosetta"],
    shuffle=False
)

# Extract true labels
y_true = np.concatenate([
    labels.numpy().ravel()
    for _, labels in test_ds
]).astype(int)

# Load both models
models = {
    "Original": "models/best_model.keras",
    "Fine-tuned": "models/latte_art_fine_tuned.keras"
}

for name, path in models.items():

    print("\n" + "=" * 45)
    print(name.upper())
    print("=" * 45)

    model = tf.keras.models.load_model(path)

    # Predictions
    predictions = model.predict(test_ds, verbose=0)

    y_pred = (predictions.ravel() >= 0.5).astype(int)

    # Accuracy
    accuracy = accuracy_score(y_true, y_pred)

    print(f"\nAccuracy: {accuracy * 100:.2f}%")

    # Classification report
    print("\nClassification Report:")

    print(classification_report(
        y_true,
        y_pred,
        target_names=["Heart", "Rosetta"],
        zero_division=0
    ))

    # Confusion matrix
    print("\nConfusion Matrix:")

    print(confusion_matrix(y_true, y_pred))
