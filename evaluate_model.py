
import tensorflow as tf
import numpy as np
from pathlib import Path

# Configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

TEST_DIR = Path("data/raw/latte-art/latte-art/test")
MODEL_PATH = "models/best_model.keras"

# Load model
print("Loading trained model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["heart", "rosetta"],
    shuffle=False
)

# Get true labels
y_true = np.concatenate([
    labels.numpy().flatten()
    for _, labels in test_ds
]).astype(int)

# Predict probabilities
print("\nEvaluating model...")
predictions = model.predict(test_ds, verbose=1).flatten()

# Convert probabilities into classes
y_pred = (predictions >= 0.5).astype(int)

# Confusion matrix
cm = np.zeros((2, 2), dtype=int)

for true, pred in zip(y_true, y_pred):
    cm[true, pred] += 1

print("\n========== CONFUSION MATRIX ==========")
print("              Predicted")
print("             Heart  Rosetta")
print(f"Actual Heart   {cm[0,0]:3d}    {cm[0,1]:3d}")
print(f"Actual Rosetta {cm[1,0]:3d}    {cm[1,1]:3d}")

# Classification report
print("\n========== CLASSIFICATION REPORT ==========")

for i, name in enumerate(["Heart", "Rosetta"]):
    tp = cm[i, i]
    fp = cm[:, i].sum() - tp
    fn = cm[i, :].sum() - tp

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"\n{name}:")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

accuracy = np.mean(y_true == y_pred)

print(f"\nOverall accuracy: {accuracy * 100:.2f}%")
print("\nEvaluation completed!")
