
import os
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import math

DATASET = Path("data/raw/latte-art/latte-art")
OUTPUT = Path("contact_sheets")

OUTPUT.mkdir(exist_ok=True)

CLASSES = ["heart", "rosetta"]
SPLITS = ["train", "valid", "test"]

THUMB_SIZE = (140, 140)
CELL_WIDTH = 170
CELL_HEIGHT = 185
COLUMNS = 5

for class_name in CLASSES:

    images = []

    for split in SPLITS:
        folder = DATASET / split / class_name

        if not folder.exists():
            continue

        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue

            try:
                img = Image.open(path).convert("RGB")
                img.thumbnail(THUMB_SIZE)

                images.append((img.copy(), path.name, split))

            except Exception as e:
                print(f"Skipping {path}: {e}")

    rows = math.ceil(len(images) / COLUMNS)

    sheet = Image.new(
        "RGB",
        (COLUMNS * CELL_WIDTH, rows * CELL_HEIGHT),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, (img, filename, split) in enumerate(images):

        x = (i % COLUMNS) * CELL_WIDTH
        y = (i // COLUMNS) * CELL_HEIGHT

        px = x + (CELL_WIDTH - img.width) // 2
        sheet.paste(img, (px, y))

        draw.text(
            (x + 5, y + 145),
            split.upper(),
            fill="blue"
        )

        draw.text(
            (x + 5, y + 162),
            filename[:22],
            fill="black"
        )

    output_file = OUTPUT / f"{class_name}_contact_sheet.jpg"

    sheet.save(output_file, quality=90)

    print(f"Saved: {output_file}")
    print(f"Images: {len(images)}")

print("\nCONTACT SHEETS CREATED!")
