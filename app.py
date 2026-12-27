
from pathlib import Path
import io

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "MobileNetV2_extended_best.keras"

# Load only the Real/Fake authenticity model
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Real/Fake model not found at {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

print("Loaded Real/Fake model:", MODEL_PATH)
print("Model input shape:", model.input_shape)
print("Model output shape:", model.output_shape)

app = FastAPI(title="Currency Authenticity Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Currency Detection API is running",
        "model": "Real/Fake Detection"
    }


@app.post("/predict")
async def predict_currency(file: UploadFile = File(...)):
    if file.content_type not in {
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/jpg",
    }:
        raise HTTPException(
            status_code=400,
            detail="Upload a JPG, PNG, or WEBP image."
        )

    try:
        contents = await file.read()

        if len(contents) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image must be 10 MB or smaller."
            )

        image = tf.keras.utils.load_img(
            io.BytesIO(contents),
            target_size=(128, 128),
            color_mode="rgb",
            interpolation="bilinear",
        )

        image_array = tf.keras.utils.img_to_array(image)
        image_array = np.expand_dims(image_array, axis=0)

        # Model handles MobileNetV2 preprocessing internally.
        # Pass raw pixel values (0-255).
        probability = float(
            model.predict(image_array, verbose=0)[0][0]
        )

        # Training class order: ['fake', 'real']
        prediction = "Real" if probability >= 0.5 else "Fake"

        confidence = (
            probability if prediction == "Real"
            else 1.0 - probability
        )

        return {
            "filename": file.filename,
            "prediction": prediction,
            "confidence_percent": round(confidence * 100, 2),
            "real_probability_percent": round(probability * 100, 2),
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Could not process image: {error}"
        )
    finally:
        await file.close()
