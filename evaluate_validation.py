
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "archive" / "dataset" / "validation"
MODEL_PATH = ROOT / "models" / "MobileNetV2.keras"

IMG_SIZE = (128, 128)
BATCH_SIZE = 16

print("Loading saved MobileNetV2 model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Loading validation images...")
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

class_names = val_ds.class_names
print("Class order:", class_names)

# Keep the exact image order used by the dataset.
image_paths = val_ds.file_paths

y_true = np.concatenate([
    labels.numpy() for _, labels in val_ds
]).astype(int)

# The model already contains its input rescaling layer.
probabilities = model.predict(val_ds, verbose=1).reshape(-1)
y_pred = (probabilities >= 0.5).astype(int)

print("\nCONFUSION MATRIX")
print("Rows = Actual, Columns = Predicted")
print("Class order:", class_names)
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=class_names,
    zero_division=0,
    digits=4,
))

print("\nMISCLASSIFIED VALIDATION IMAGES")
mistakes = 0

for i, (actual, predicted) in enumerate(zip(y_true, y_pred)):
    if actual != predicted:
        mistakes += 1
        print(
            f"Actual: {class_names[actual]:5} | "
            f"Predicted: {class_names[predicted]:5} | "
            f"Real probability: {probabilities[i] * 100:.2f}% | "
            f"File: {image_paths[i]}"
        )

print(f"\nTotal validation images: {len(y_true)}")
print(f"Incorrect predictions: {mistakes}")
print(f"Correct predictions: {len(y_true) - mistakes}")
print(f"Validation accuracy: {np.mean(y_true == y_pred) * 100:.2f}%")
