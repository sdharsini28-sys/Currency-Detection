import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "archive" / "dataset"
OUTPUT = ROOT / "models"
OUTPUT.mkdir(exist_ok=True)

IMG_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 50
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
print("Class order:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# Build MobileNetV2 with its expected input preprocessing.
inputs = tf.keras.Input(shape=(128, 128, 3))

x = tf.keras.layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1,
)(inputs)

base = tf.keras.applications.MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights="imagenet",
)

# First train the new classification head.
base.trainable = False

x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(
    1, activation="sigmoid"
)(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

BEST_MODEL = OUTPUT / "MobileNetV2_v2.keras"

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(BEST_MODEL),
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
        verbose=1,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=1e-6,
        verbose=1,
    ),
]

start = time.time()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

print(f"\nTraining time: {(time.time() - start) / 60:.1f} minutes")
print("Epochs completed:", len(history.history["loss"]))

# Load the best checkpoint saved during training.
best_model = tf.keras.models.load_model(BEST_MODEL)

# Validation evaluation
y_val = np.concatenate([y.numpy() for _, y in val_ds]).astype(int)
val_prob = best_model.predict(val_ds, verbose=0).reshape(-1)
val_pred = (val_prob >= 0.5).astype(int)

print("\nVALIDATION RESULTS")
print("Accuracy:", round(accuracy_score(y_val, val_pred), 4))
print("Confusion matrix:")
print(confusion_matrix(y_val, val_pred))
print(classification_report(
    y_val,
    val_pred,
    labels=[0, 1],
    target_names=class_names,
    zero_division=0,
))

# Final test evaluation — keep this separate from model selection.
y_test = np.concatenate([y.numpy() for _, y in test_ds]).astype(int)
test_prob = best_model.predict(test_ds, verbose=0).reshape(-1)
test_pred = (test_prob >= 0.5).astype(int)

results = {
    "model": "MobileNetV2_v2",
    "epochs_completed": len(history.history["loss"]),
    "best_validation_accuracy": float(
        max(history.history["val_accuracy"])
    ),
    "test_accuracy": float(accuracy_score(y_test, test_pred)),
    "test_precision": float(
        precision_score(y_test, test_pred, zero_division=0)
    ),
    "test_recall": float(
        recall_score(y_test, test_pred, zero_division=0)
    ),
    "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
}

print("\nFINAL TEST RESULTS")
print(json.dumps(results, indent=2))

(OUTPUT / "MobileNetV2_v2_results.json").write_text(
    json.dumps(results, indent=2),
    encoding="utf-8",
)

print("\nNew model saved at:", BEST_MODEL)
print("Results saved at:", OUTPUT / "MobileNetV2_v2_results.json")