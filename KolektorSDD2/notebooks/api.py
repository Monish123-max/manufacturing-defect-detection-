from pathlib import Path
import io
import base64

import numpy as np
import tensorflow as tf

from PIL import Image, UnidentifiedImageError

from fastapi import FastAPI, File, UploadFile, HTTPException


# Initialize FastAPI
app = FastAPI(
    title="Manufacturing Defect Detection API",
    description="U-Net Deep Learning API for manufacturing defect segmentation",
    version="1.1"
)


# Model path
MODEL_PATH = (
    Path(__file__).resolve().parent
    / "manufacturing_defect_detection_unet.keras"
)

# Settings
THRESHOLD = 0.2          # best threshold from validation (same as notebook)
MIN_DEFECT_PIXELS = 50   # ignore tiny noise; fewer pixels than this = no defect


# Load model
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)


# Preprocessing (same as training)
def preprocess_image(image):

    image = image.convert("L")

    image = image.resize((320, 128))

    image_array = np.array(
        image,
        dtype=np.float32
    ) / 255.0

    image_array = image_array[np.newaxis, ..., np.newaxis]

    return image_array


# Root endpoint
@app.get("/")
def home():

    return {
        "message": "Manufacturing Defect Detection API is running",
        "model": "U-Net",
        "status": "Active"
    }


# Prediction endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Read and validate the uploaded image
    image_bytes = await file.read()

    try:
        image = Image.open(io.BytesIO(image_bytes))
    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image"
        )

    try:

        # Preprocess
        processed_image = preprocess_image(image)

        # Prediction
        prediction = model.predict(
            processed_image,
            verbose=0
        )

        probability_map = prediction[0, ..., 0]

        # Apply threshold
        predicted_mask = (
            probability_map >= THRESHOLD
        ).astype(np.uint8)

        # Defect statistics
        defect_pixels = int(predicted_mask.sum())

        total_pixels = predicted_mask.size

        defect_percentage = (
            defect_pixels / total_pixels
        ) * 100

        # Convert mask to PNG
        mask_image = Image.fromarray(
            predicted_mask * 255
        )

        buffer = io.BytesIO()

        mask_image.save(
            buffer,
            format="PNG"
        )

        # Encode image into Base64
        encoded_mask = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        # API response
        return {
            "filename": file.filename,
            "prediction": (
                "Defect Detected"
                if defect_pixels >= MIN_DEFECT_PIXELS
                else "No Defect Detected"
            ),
            "threshold": THRESHOLD,
            "min_defect_pixels": MIN_DEFECT_PIXELS,
            "defect_pixels": defect_pixels,
            "defect_percentage": round(
                defect_percentage, 4
            ),
            "mask_image_base64": encoded_mask
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )