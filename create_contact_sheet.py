
from pathlib import Path
from PIL import Image, ImageDraw
import math

SOURCE = Path("misclassified_samples")
OUTPUT = Path("misclassified_contact_sheet.jpg")

folders = sorted(SOURCE.iterdir())
items = []

for folder in folders:
    if not folder.is_dir():
        continue

    for path in folder.iterdir():
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            items.append((path, folder.name))

columns = 4
cell_width = 320
cell_height = 250
rows = math.ceil(len(items) / columns)

sheet = Image.new(
    "RGB",
    (columns * cell_width, rows * cell_height),
    "white"
)

draw = ImageDraw.Draw(sheet)

for index, (path, label) in enumerate(items):
    x = (index % columns) * cell_width
    y = (index // columns) * cell_height

    try:
        image = Image.open(path).convert("RGB")
        image.thumbnail((300, 195))

        sheet.paste(image, (x + 10, y + 10))

        draw.text(
            (x + 10, y + 212),
            label,
            fill="black"
        )

        draw.text(
            (x + 10, y + 230),
            path.name,
            fill="black"
        )

    except Exception as error:
        print(f"Could not load {path.name}: {error}")

sheet.save(OUTPUT, quality=90)

print(f"Contact sheet saved: {OUTPUT.resolve()}")
print(f"Images included: {len(items)}")
