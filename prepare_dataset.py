
import numpy as np
import tensorflow as tf
from pathlib import Path
import matplotlib.pyplot as plt

# Dataset configuration
DATASET_PATH = Path("data/raw/latte-art/latte-art")
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

CLASSES = ["heart", "rosetta"]

# Load images from each dataset split
def load_dataset(split):

    images = []
    labels = []

    for label, class_name in enumerate(CLASSES):

        folder = DATASET_PATH / split / class_name

        for image_path in folder.glob("*"):

            try:
                img = tf.keras.utils.load_img(
                    image_path,
                    target_size=IMG_SIZE
                )

                img_array = tf.keras.utils.img_to_array(img)

                # Normalize pixels from 0-255 to 0-1
                img_array = img_array / 255.0

                images.append(img_array)
                labels.append(label)

            except Exception as e:
                print(f"Skipping {image_path}: {e}")

    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    return X, y


# Load all three splits
X_train, y_train = load_dataset("train")
X_valid, y_valid = load_dataset("valid")
X_test, y_test = load_dataset("test")


# Display dataset information
print("\n===== DATASET INFORMATION =====")

print("Training images:", X_train.shape)
print("Training labels:", y_train.shape)

print("Validation images:", X_valid.shape)
print("Validation labels:", y_valid.shape)

print("Test images:", X_test.shape)
print("Test labels:", y_test.shape)

print("\nClass mapping:")
print("0 =", CLASSES[0])
print("1 =", CLASSES[1])

print("\nPixel range:")
print("Minimum:", X_train.min())
print("Maximum:", X_train.max())


# Visualize preprocessed images
fig, axes = plt.subplots(2, 4, figsize=(12, 6))

for i, ax in enumerate(axes.flat):

    ax.imshow(X_train[i])
    ax.set_title(CLASSES[y_train[i]])
    ax.axis("off")

plt.suptitle("Preprocessed Latte Art Images")
plt.tight_layout()

plt.savefig("preprocessed_dataset.png", dpi=150)
plt.show()
