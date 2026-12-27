
from pathlib import Path
import sys
import numpy as np
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "MobileNetV2.keras"

model = tf.keras.models.load_model(MODEL_PATH)

def predict_currency(image_path):
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = tf.keras.utils.load_img(
        image_path,
        target_size=(128, 128)
    )

    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)
    

    probability = float(model.predict(image_array, verbose=0)[0][0])



    # Training class order: ['fake', 'real']
    prediction = "Real" if probability >= 0.5 else "Fake"
    confidence = probability if prediction == "Real" else 1 - probability

    return {
        "prediction": prediction,
        "confidence_percent": round(confidence * 100, 2),
        "real_probability_percent": round(probability * 100, 2),
    }

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print('Usage: python predict_currency.py "path-to-image"')
        raise SystemExit(1)

    try:
        print(predict_currency(sys.argv[1]))
    except Exception as error:
        print(f"Prediction failed: {error}")
        raise SystemExit(1)
