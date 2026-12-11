from pathlib import Path
from PIL import Image
import imagehash
import hashlib
import csv

DATA_DIR = Path("data/raw/latte-art/latte-art")

SPLITS = ["train", "valid", "test"]
CLASSES = ["heart", "rosetta"]

records = []

print("\nSCANNING DATASET...\n")

for split in SPLITS:
    for cls in CLASSES:
        folder = DATA_DIR / split / cls

        if not folder.exists():
            print(f"Missing folder: {folder}")
            continue

        for file in folder.iterdir():
            if not file.is_file():
                continue

            try:
                with Image.open(file) as img:
                    phash = str(imagehash.phash(img))
                    dimensions = img.size

                    exif = img.getexif()
                    metadata = {
                        Image.ExifTags.TAGS.get(k, str(k)): str(v)
                        for k, v in exif.items()
                        if k in Image.ExifTags.TAGS
                    }

                sha = hashlib.sha256(file.read_bytes()).hexdigest()

                records.append({
                    "file": file.name,
                    "path": str(file),
                    "split": split,
                    "class": cls,
                    "width": dimensions[0],
                    "height": dimensions[1],
                    "sha256": sha,
                    "phash": phash,
                    "camera": metadata.get("Model", ""),
                    "software": metadata.get("Software", ""),
                    "date": metadata.get("DateTimeOriginal", "")
                })

            except Exception as e:
                print(f"Could not read {file}: {e}")

print(f"Total images scanned: {len(records)}")

# 1. Exact duplicates
print("\n========== EXACT DUPLICATES ==========")

hash_groups = {}

for r in records:
    hash_groups.setdefault(r["sha256"], []).append(r)

exact_count = 0

for group in hash_groups.values():
    if len(group) > 1:
        exact_count += 1
        print("\nDuplicate group:")
        for r in group:
            print(f"  {r['split']}/{r['class']}/{r['file']}")

if exact_count == 0:
    print("No exact duplicates found.")

# 2. Visually similar images
print("\n========== SIMILAR IMAGES ==========")

similar_count = 0

for i in range(len(records)):
    for j in range(i + 1, len(records)):
        a = records[i]
        b = records[j]

        distance = imagehash.hex_to_hash(a["phash"]) - \
                   imagehash.hex_to_hash(b["phash"])

        if distance <= 5:
            similar_count += 1
            print(f"\nSimilarity distance: {distance}")
            print(f"  {a['path']}")
            print(f"  {b['path']}")

if similar_count == 0:
    print("No highly similar pairs found.")

# 3. Metadata
print("\n========== IMAGE METADATA ==========")

for r in records:
    if r["camera"] or r["software"] or r["date"]:
        print(
            f"{r['path']} | "
            f"Camera: {r['camera']} | "
            f"Software: {r['software']} | "
            f"Date: {r['date']}"
        )

# 4. Export report
with open("dataset_audit.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

print("\nAudit report saved as dataset_audit.csv")
print("\nAUDIT COMPLETED!")
