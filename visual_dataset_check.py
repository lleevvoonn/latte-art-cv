
import os
import random
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from collections import defaultdict

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_DIR = "data/raw/latte-art/latte-art"

CLASSES = ["heart", "rosetta"]
SPLITS = ["train", "valid", "test"]

SAMPLES_PER_CLASS = 12
IMAGE_SIZE = (224, 224)

# ==========================================
# 1. LOAD DATASET
# ==========================================

print("\nSCANNING DATASET...")

images = []

for split in SPLITS:
    for class_name in CLASSES:

        folder = os.path.join(
            DATASET_DIR, split, class_name
        )

        if not os.path.isdir(folder):
            print("WARNING: Missing folder:", folder)
            continue

        for filename in os.listdir(folder):

            if filename.lower().endswith(
                (".jpg", ".jpeg", ".png", ".webp")
            ):
                images.append({
                    "path": os.path.join(folder, filename),
                    "filename": filename,
                    "split": split,
                    "class": class_name
                })

df = pd.DataFrame(images)

print("\nDATASET SUMMARY")
print("=" * 45)

print(df.groupby(["split", "class"]).size())

print("\nTOTAL IMAGES:", len(df))

# ==========================================
# 2. CHECK EXACT DUPLICATES
# ==========================================

print("\nCHECKING EXACT DUPLICATES...")

hash_groups = defaultdict(list)

for path in df["path"]:

    with open(path, "rb") as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()

    hash_groups[file_hash].append(path)

duplicates = {
    h: paths
    for h, paths in hash_groups.items()
    if len(paths) > 1
}

if duplicates:
    print("\nEXACT DUPLICATES FOUND:")

    for paths in duplicates.values():
        print("\n".join(paths))
        print("-" * 30)

else:
    print("No exact duplicates found.")

# ==========================================
# 3. RANDOM VISUAL INSPECTION
# ==========================================

print("\nGENERATING VISUAL INSPECTION...")

for class_name in CLASSES:

    class_df = df[df["class"] == class_name]

    sample_count = min(
        SAMPLES_PER_CLASS,
        len(class_df)
    )

    samples = class_df.sample(
        n=sample_count,
        random_state=42
    )

    fig, axes = plt.subplots(
        3, 4,
        figsize=(15, 11)
    )

    fig.suptitle(
        f"Visual Inspection: {class_name.upper()}",
        fontsize=18
    )

    axes = axes.flatten()

    for ax, (_, row) in zip(axes, samples.iterrows()):

        img = Image.open(row["path"]).convert("RGB")

        ax.imshow(img)

        ax.set_title(
            f"{row['split']} | {row['filename'][:20]}",
            fontsize=8
        )

        ax.axis("off")

    for ax in axes[sample_count:]:
        ax.axis("off")

    plt.tight_layout()

    output = f"inspection_{class_name}.jpg"

    plt.savefig(output, dpi=150)

    print("Saved:", output)

    plt.show()

# ==========================================
# 4. IMAGE DIMENSION CHECK
# ==========================================

print("\nCHECKING IMAGE DIMENSIONS...")

dimensions = []

for path in df["path"]:

    try:
        with Image.open(path) as img:
            dimensions.append({
                "path": path,
                "width": img.width,
                "height": img.height
            })

    except Exception as e:
        print("CORRUPTED IMAGE:", path, e)

dimensions_df = pd.DataFrame(dimensions)

print(
    dimensions_df.groupby(
        ["width", "height"]
    ).size()
)

# ==========================================
# 5. EXPORT DATASET REPORT
# ==========================================

df.to_csv(
    "visual_dataset_report.csv",
    index=False
)

print("\n====================================")
print("VISUAL DATASET CHECK COMPLETED!")
print("====================================")
print("Generated:")
print("- inspection_heart.jpg")
print("- inspection_rosetta.jpg")
print("- visual_dataset_report.csv")
