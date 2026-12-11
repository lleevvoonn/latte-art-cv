
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

TEST_DIR = Path("data/raw/latte-art/latte-art/test")
MODEL_PATH = "models/latte_art_model.keras"

CLASS_NAMES = ["heart", "rosetta"]

# ==========================================
# 2. LOAD TEST DATASET
# ==========================================

print("\nLoading test dataset...")

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=CLASS_NAMES,
    shuffle=False
)

# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

print("\nLoading trained model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

# ==========================================
# 4. GENERATE PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

images_list = []
labels_list = []

for images, labels in test_ds:
    images_list.extend(images.numpy())
    labels_list.extend(labels.numpy().flatten())

images_array = np.array(images_list)
y_true = np.array(labels_list).astype(int)

probabilities = model.predict(test_ds, verbose=1).flatten()

y_pred = (probabilities >= 0.5).astype(int)

# Confidence of the predicted class
confidence = np.where(
    y_pred == 1,
    probabilities,
    1 - probabilities
)

# ==========================================
# 5. IDENTIFY INCORRECT PREDICTIONS
# ==========================================

wrong_indices = np.where(y_true != y_pred)[0]

print("\n" + "=" * 45)
print("ERROR ANALYSIS")
print("=" * 45)

print(f"Total test images: {len(y_true)}")
print(f"Correct predictions: {len(y_true) - len(wrong_indices)}")
print(f"Incorrect predictions: {len(wrong_indices)}")

for i in wrong_indices:
    print(
        f"\nImage {i + 1:02d}: "
        f"Actual={CLASS_NAMES[y_true[i]]}, "
        f"Predicted={CLASS_NAMES[y_pred[i]]}, "
        f"Confidence={confidence[i]:.4f}"
    )

# ==========================================
# 6. VISUALIZE INCORRECT PREDICTIONS
# ==========================================

if len(wrong_indices) > 0:

    cols = min(3, len(wrong_indices))
    rows = int(np.ceil(len(wrong_indices) / cols))

    plt.figure(figsize=(5 * cols, 5 * rows))

    for position, idx in enumerate(wrong_indices):

        plt.subplot(rows, cols, position + 1)

        plt.imshow(images_array[idx].astype("uint8"))

        actual = CLASS_NAMES[y_true[idx]]
        predicted = CLASS_NAMES[y_pred[idx]]

        plt.title(
            f"Actual: {actual}\n"
            f"Predicted: {predicted}\n"
            f"Confidence: {confidence[idx]:.2%}",
            color="red"
        )

        plt.axis("off")

    plt.suptitle(
        "Incorrectly Classified Latte Art Images",
        fontsize=16
    )

    plt.tight_layout()

    Path("models").mkdir(exist_ok=True)

    plt.savefig(
        "models/error_analysis.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()

else:
    print("\nNo incorrect predictions!")

print("\nError analysis completed!")
