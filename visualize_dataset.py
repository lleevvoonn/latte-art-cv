
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import random

# Dataset directory
root = Path("data/raw/latte-art/latte-art/train")

# Classes
classes = ["heart", "rosetta"]

# Create visualization
fig, axes = plt.subplots(2, 4, figsize=(12, 7))

for row, cls in enumerate(classes):

    # Get 4 random images
    image_paths = list((root / cls).glob("*.jpg"))
    images = random.sample(image_paths, min(4, len(image_paths)))

    for col, path in enumerate(images):

        img = Image.open(path)

        axes[row, col].imshow(img)
        axes[row, col].set_title(cls.capitalize())
        axes[row, col].axis("off")

plt.suptitle("Latte Art Dataset - Training Images", fontsize=16)
plt.tight_layout()

# Save visualization
plt.savefig("dataset_visualization.png", dpi=150)

# Display visualization
plt.show()
