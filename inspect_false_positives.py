from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "models/MobileNetV2_extended_best.keras"
TEST_FOLDER = Path("archive/dataset/testing/fake")

model = tf.keras.models.load_model(MODEL_PATH)

false_positives = []

for path in TEST_FOLDER.iterdir():
    if not path.is_file():
        continue

    try:
        with Image.open(path) as img:
            original_size = img.size
            img = img.convert("RGB").resize((128, 128))

        image_array = tf.keras.utils.img_to_array(img)
        image_array = np.expand_dims(image_array, axis=0)
    

        real_probability = float(
            model.predict(image_array, verbose=0)[0][0]
        )

        if real_probability >= 0.5:
            false_positives.append(
                (path.name, original_size, real_probability * 100)
            )

    except Exception as error:
        print(f"Error processing {path.name}: {error}")

false_positives.sort(key=lambda item: item[2], reverse=True)

print("\n===== FAKE IMAGES PREDICTED AS REAL =====")
print("Total:", len(false_positives))

for name, size, probability in false_positives:
    print(f"\nFilename: {name}")
    print(f"Original size: {size}")
    print(f"Real probability: {probability:.2f}%")