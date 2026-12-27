import os
import math
import pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont

# Run this script from D:\Currency-Detection
CSV_PATH = r"realfake_denomination_reports\denomination_predictions.csv"
DATASET_ROOT = r"archive\dataset"
OUTPUT_DIR = r"realfake_denomination_reports\low_confidence_contact_sheets"

CONFIDENCE_LIMIT = 60.0
COLUMNS = 5
ROWS = 8
CELL_WIDTH = 220
CELL_HEIGHT = 190
IMAGES_PER_SHEET = COLUMNS * ROWS

os.makedirs(OUTPUT_DIR, exist_ok=True)

if not os.path.isfile(CSV_PATH):
    raise FileNotFoundError(
        f"CSV not found: {CSV_PATH}\n"
        "Run this script from the D:\\Currency-Detection project folder."
    )

df = pd.read_csv(CSV_PATH)
required_columns = [
    "Dataset Split",
    "Authenticity Folder",
    "Filename",
    "Denomination Prediction",
    "Denomination Confidence",
]
missing = [column for column in required_columns if column not in df.columns]
if missing:
    raise ValueError(f"CSV is missing columns: {missing}")

low = df[df["Denomination Confidence"] < CONFIDENCE_LIMIT].copy()
low = low.sort_values("Denomination Confidence", ascending=True)

if low.empty:
    print(f"No images found below {CONFIDENCE_LIMIT:.0f}% confidence.")
    raise SystemExit

try:
    font = ImageFont.truetype("arial.ttf", 13)
    title_font = ImageFont.truetype("arial.ttf", 15)
except OSError:
    font = ImageFont.load_default()
    title_font = font

total_sheets = math.ceil(len(low) / IMAGES_PER_SHEET)
print(f"Found {len(low)} images below {CONFIDENCE_LIMIT:.0f}% confidence.")
print(f"Creating {total_sheets} contact sheets...")

for sheet_index in range(total_sheets):
    batch = low.iloc[
        sheet_index * IMAGES_PER_SHEET:
        (sheet_index + 1) * IMAGES_PER_SHEET
    ]

    sheet = Image.new(
        "RGB",
        (COLUMNS * CELL_WIDTH, ROWS * CELL_HEIGHT),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    for position, (_, row) in enumerate(batch.iterrows()):
        col = position % COLUMNS
        row_index = position // COLUMNS
        x = col * CELL_WIDTH
        y = row_index * CELL_HEIGHT

        image_path = os.path.join(
            DATASET_ROOT,
            str(row["Dataset Split"]),
            str(row["Authenticity Folder"]),
            str(row["Filename"])
        )

        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                image.thumbnail((CELL_WIDTH - 16, 112))
                image_x = x + (CELL_WIDTH - image.width) // 2
                image_y = y + 5
                sheet.paste(image, (image_x, image_y))
        except Exception as error:
            draw.rectangle(
                [x + 8, y + 8, x + CELL_WIDTH - 8, y + 115],
                outline="red",
                width=2
            )
            draw.text((x + 14, y + 45), "Image unavailable", fill="red", font=font)

        details = [
            f'{row["Denomination Prediction"]}  |  {float(row["Denomination Confidence"]):.1f}%',
            f'{row["Dataset Split"]} / {row["Authenticity Folder"]}',
            str(row["Filename"])[:30],
        ]

        text_y = y + 124
        for line_number, line in enumerate(details):
            draw.text(
                (x + 7, text_y + line_number * 19),
                line,
                fill="black",
                font=title_font if line_number == 0 else font
            )

        draw.rectangle(
            [x, y, x + CELL_WIDTH - 1, y + CELL_HEIGHT - 1],
            outline="gray",
            width=1
        )

    output_path = os.path.join(
        OUTPUT_DIR,
        f"low_confidence_page_{sheet_index + 1:02d}.jpg"
    )
    sheet.save(output_path, quality=90)
    print(f"Saved: {output_path}")

print("\nCompleted.")
print("Contact sheets folder:", OUTPUT_DIR)
print("Each page contains up to 40 images, sorted from lowest confidence upward.")
