from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image

app = Flask(__name__)

# Load trained model
MODEL_PATH = "waste_classifier_mobilenetv2.h5"
model = load_model(MODEL_PATH)

# Class names (must match your training)
classes = ["glass", "metal", "organic", "paper", "plastic"]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "No file uploaded!"

    file = request.files["file"]
    if file.filename == "":
        return "No file selected!"

    # Save image to a temporary folder
    img_path = os.path.join("static", "uploads", file.filename)
    os.makedirs(os.path.dirname(img_path), exist_ok=True)
    file.save(img_path)

    # Preprocess image
    img = Image.open(img_path).convert("RGB")
    img = img.resize((224, 224))
    img_array = np.expand_dims(np.array(img) / 255.0, axis=0)

    # Predict
    preds = model.predict(img_array)
    class_idx = np.argmax(preds)
    confidence = float(preds[0][class_idx]) * 100

    predicted_class = classes[class_idx]
    return render_template(
        "index.html",
        prediction=predicted_class,
        confidence=round(confidence, 2),
        image_file=file.filename,
    )


if __name__ == "__main__":
    app.run(debug=True)
