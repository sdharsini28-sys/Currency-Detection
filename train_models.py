
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "archive" / "dataset"
OUTPUT = ROOT / "models"
OUTPUT.mkdir(exist_ok=True)

IMG_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 3
SEED = 42

tf.keras.utils.set_random_seed(SEED)

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "training",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    seed=SEED,
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "validation",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)
test_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "testing",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

class_names = train_ds.class_names
print("Classes:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

def make_cnn():
    model = models.Sequential([
        layers.Input(shape=(128, 128, 3)),
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(16, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model

def make_transfer_model(backbone_name):
    inputs = layers.Input(shape=(128, 128, 3))
    x = layers.Rescaling(1.0 / 255)(inputs)

    if backbone_name == "MobileNetV2":
        base = tf.keras.applications.MobileNetV2(
            input_shape=(128, 128, 3),
            include_top=False,
            weights="imagenet",
        )
    else:
        base = tf.keras.applications.EfficientNetB0(
            input_shape=(128, 128, 3),
            include_top=False,
            weights="imagenet",
        )

    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    return models.Model(inputs, outputs)

model_builders = {
    "CustomCNN": make_cnn,
    "MobileNetV2": lambda: make_transfer_model("MobileNetV2"),
    "EfficientNetB0": lambda: make_transfer_model("EfficientNetB0"),
}

results = []

for name, builder in model_builders.items():
    print(f"\n{'=' * 55}\nTraining {name}\n{'=' * 55}")
    start = time.time()

    model = builder()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=1,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    y_true = np.concatenate([y.numpy() for _, y in test_ds]).astype(int)
    probabilities = model.predict(test_ds, verbose=0).reshape(-1)
    y_pred = (probabilities >= 0.5).astype(int)

    result = {
        "model": name,
        "epochs_completed": len(history.history["loss"]),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "training_seconds": round(time.time() - start, 1),
    }
    results.append(result)

    model.save(OUTPUT / f"{name}.keras")
    print("RESULT:", json.dumps(result, indent=2))

results.sort(key=lambda x: x["best_val_accuracy"], reverse=True)

(OUTPUT / "comparison.json").write_text(
    json.dumps(results, indent=2),
    encoding="utf-8",
)

print("\nFINAL MODEL COMPARISON")
for row in results:
    print(
        f"{row['model']:15} "
        f"Val Acc={row['best_val_accuracy']:.4f} "
        f"Test Acc={row['test_accuracy']:.4f} "
        f"F1={row['f1']:.4f} "
        f"Time={row['training_seconds']} sec"
    )

print("\nModels saved in:", OUTPUT)
print("Comparison saved in:", OUTPUT / "comparison.json")
print("Class order:", class_names)
