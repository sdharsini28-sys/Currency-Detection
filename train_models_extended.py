import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "archive" / "dataset"
OUTPUT = ROOT / "models"
OUTPUT.mkdir(exist_ok=True)

IMG_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 30
PATIENCE = 5
SEED = 42
tf.keras.utils.set_random_seed(SEED)

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "training", image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    seed=SEED, label_mode="binary"
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "validation", image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    shuffle=False, label_mode="binary"
)
test_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "testing", image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    shuffle=False, label_mode="binary"
)

class_names = train_ds.class_names
print("Class order:", class_names)
if class_names != ["fake", "real"]:
    raise ValueError(f"Expected class order ['fake', 'real'], got {class_names}")

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)
y_true = np.concatenate([y.numpy().reshape(-1) for _, y in test_ds]).astype(int)

def make_cnn():
    return models.Sequential([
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
    ], name="CustomCNN")

def make_mobilenetv2():
    inputs = layers.Input(shape=(128, 128, 3))
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)
    base = tf.keras.applications.MobileNetV2(
        input_shape=(128, 128, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inputs, outputs, name="MobileNetV2")

def make_efficientnetb0():
    inputs = layers.Input(shape=(128, 128, 3))
    # EfficientNetB0 includes its own input rescaling in tf.keras.
    base = tf.keras.applications.EfficientNetB0(
        input_shape=(128, 128, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inputs, outputs, name="EfficientNetB0")

builders = {
    "CustomCNN": make_cnn,
    "MobileNetV2": make_mobilenetv2,
    "EfficientNetB0": make_efficientnetb0,
}
results = []

for name, builder in builders.items():
    print("\\n" + "=" * 55 + f"\\nTraining {name}\\n" + "=" * 55)
    start = time.time()
    model = builder()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    # New names preserve all existing model files.
    model_path = OUTPUT / f"{name}_extended.keras"
    checkpoint_path = OUTPUT / f"{name}_extended_best.keras"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path, monitor="val_loss", mode="min",
            save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=PATIENCE,
            restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2,
            min_lr=1e-6, verbose=1
        ),
    ]

    history = model.fit(
        train_ds, validation_data=val_ds, epochs=EPOCHS,
        callbacks=callbacks, verbose=1
    )

    best_model = tf.keras.models.load_model(checkpoint_path)
    probabilities = best_model.predict(test_ds, verbose=0).reshape(-1)
    y_pred = (probabilities >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=class_names,
        output_dict=True, zero_division=0
    )

    result = {
        "model": name,
        "epochs_completed": len(history.history["loss"]),
        "best_epoch_by_val_loss": int(np.argmin(history.history["val_loss"]) + 1),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "best_val_loss": float(min(history.history["val_loss"])),
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_real_positive": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_real_positive": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_real_positive": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "fake_predicted_as_real": int(cm[0, 1]),
        "real_predicted_as_fake": int(cm[1, 0]),
        "confusion_matrix_labels_order": class_names,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "training_seconds": round(time.time() - start, 1),
        "model_file": model_path.name,
        "best_checkpoint_file": checkpoint_path.name,
    }

    best_model.save(model_path)
    history_json = {k: [float(v) for v in values] for k, values in history.history.items()}
    (OUTPUT / f"{name}_extended_history.json").write_text(
        json.dumps(history_json, indent=2), encoding="utf-8"
    )
    results.append(result)
    print("RESULT:", json.dumps(result, indent=2))

# Compare using validation loss; do not select a model based on test results.
results.sort(key=lambda row: row["best_val_loss"])
(OUTPUT / "comparison_extended.json").write_text(
    json.dumps(results, indent=2), encoding="utf-8"
)

print("\\nEXTENDED TRAINING COMPARISON")
for row in results:
    print(
        f"{row['model']:15} Epochs={row['epochs_completed']:2} "
        f"Val Acc={row['best_val_accuracy']:.4f} "
        f"Val Loss={row['best_val_loss']:.4f} "
        f"Test Acc={row['test_accuracy']:.4f} "
        f"Fake->Real={row['fake_predicted_as_real']}"
    )
print("\\nNew models saved in:", OUTPUT)
print("Existing models were not overwritten.")
