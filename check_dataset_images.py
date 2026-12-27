
from pathlib import Path
from collections import Counter
from PIL import Image

DATASET = Path("archive/dataset")

for split in ["training", "validation", "testing"]:
    print(f"\n===== {split.upper()} =====")

    for label in ["fake", "real"]:
        folder = DATASET / split / label
        dimensions = Counter()
        total = 0
        errors = 0

        for path in folder.iterdir():
            if not path.is_file():
                continue

            try:
                with Image.open(path) as img:
                    dimensions[img.size] += 1
                    total += 1
            except Exception:
                errors += 1

        print(f"\n{label.upper()}")
        print("Total readable images:", total)
        print("Unreadable images:", errors)
        print("Most common dimensions:")

        for size, count in dimensions.most_common(10):
            print(f"  {size}: {count}")
