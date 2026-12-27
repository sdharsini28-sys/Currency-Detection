from pathlib import Path
from PIL import Image, ImageDraw
import random

DATASET = Path("archive/dataset")
random.seed(42)

samples = []

for split in ["training", "validation", "testing"]:
    for label in ["fake", "real"]:
        folder = DATASET / split / label
        files = [
            p for p in folder.iterdir()
            if p.is_file()
        ]

        selected = random.sample(files, min(4, len(files)))

        for path in selected:
            try:
                img = Image.open(path).convert("RGB")
                img.thumbnail((180, 130))

                samples.append((split, label, path.name, img.copy()))
            except Exception:
                pass

width = 800
cell_height = 180
height = len(samples) * cell_height

sheet = Image.new("RGB", (width, height), "white")
draw = ImageDraw.Draw(sheet)

for i, (split, label, filename, img) in enumerate(samples):
    y = i * cell_height

    sheet.paste(img, (10, y + 25))
    draw.text((210, y + 10), f"{split.upper()} - {label.upper()}", fill="black")
    draw.text((210, y + 35), filename[:75], fill="black")

output = "dataset_samples_comparison.jpg"
sheet.save(output)

print(f"Saved: {output}")