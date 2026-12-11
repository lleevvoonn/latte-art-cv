from PIL import Image, ImageDraw
from pathlib import Path

pairs = [
    (
        "data/raw/latte-art/latte-art/train/heart/heart14_jpg.rf.d65de4c63fb26f4fc2080833e8403a831.jpg",
        "data/raw/latte-art/latte-art/valid/heart/heart18_jpg.rf.ace02ebccd4945e7b085d3582ff289cb.jpg"
    ),
    (
        "data/raw/latte-art/latte-art/train/rosetta/76218840-a522-465b-a8bd-4cf6c993bc2f_jpg.rf.93ce81886199c97104a620b71e849da.jpg",
        "data/raw/latte-art/latte-art/train/rosetta/33f9dc18-6545-480f-9188-98ffc80e0f3b_jpg.rf.5d21729b7dab0948f7e13c42fb367595.jpg"
    ),
    (
        "data/raw/latte-art/latte-art/train/rosetta/385268b0-a955-4c2e-8514-15167030513b_jpg.rf.60bde93d73f1effea9248813a0376979.jpg",
        "data/raw/latte-art/latte-art/test/rosetta/6c3e984c-ff2a-4e9e-916c-5d23c2f1b1d2_jpg.rf.5371681e2a6bbc4044a341cda6a1e284.jpg"
    ),
    (
        "data/raw/latte-art/latte-art/train/rosetta/f120bde2-2f01-4b48-a779-b78acf81c52a_jpg.rf.913a9d74e5c0658741d6f510848818a5.jpg",
        "data/raw/latte-art/latte-art/train/rosetta/89849e3e-0ad3-4c9b-8393-9dc81c457b57_jpg.rf.795c85a93809e4cd658fb140b4743bb1.jpg"
    ),
    (
        "data/raw/latte-art/latte-art/train/rosetta/0663d4da-e69c-4ecd-ad0e-0029a2896e80_jpg.rf.c8e0d23de5f4d740b0f826cee3f19ef7.jpg",
        "data/raw/latte-art/latte-art/train/rosetta/36791d36-4338-4b03-a8e1-281dcfd971fd_jpg.rf.cdbf8a6b889ca9d734d1d4308dfc5855.jpg"
    )
]

width, height = 400, 330
canvas = Image.new("RGB", (width * 2, height * len(pairs)), "white")
draw = ImageDraw.Draw(canvas)

for i, pair in enumerate(pairs):
    for j, path in enumerate(pair):
        img = Image.open(path).convert("RGB")
        img.thumbnail((380, 270))

        x = j * width + 10
        y = i * height + 40

        canvas.paste(img, (x, y))

        draw.text(
            (x, i * height + 10),
            f"Pair {i+1} - {'A' if j == 0 else 'B'}",
            fill="black"
        )

canvas.save("duplicate_comparison.jpg")
print("Saved: duplicate_comparison.jpg")
