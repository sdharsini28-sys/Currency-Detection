from pathlib import Path
from PIL import Image

DATASET = Path("archive/dataset")

for split in ["training", "validation", "testing"]:
    print(f"\n===== {split.upper()} =====")

    for label in ["fake", "real"]:
        folder = DATASET / split / label
        small_images = []

        for path in folder.iterdir():
            if not path.is_file():
                continue

            try:
                with Image.open(path) as img:
                    if img.size == (100, 100):
                        small_images.append(path.name)
            except Exception:
                pass

        print(f"{label.upper()}: {len(small_images)} images of 100x100")

        for name in small_images[:5]:
            print("  ", name)