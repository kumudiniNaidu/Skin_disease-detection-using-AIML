from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)

# Folder for uploaded images
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load trained model
model = tf.keras.models.load_model("skin_disease_model.h5")

IMG_SIZE = 224

# ⚠ MUST match order used during training
class_names = ["benign", "melanoma", "nevus"]

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    confidence = ""
    img_path = ""

    if request.method == "POST":
        file = request.files["image"]

        if file:
            path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(path)

            # Preprocess image
            img = Image.open(path).convert("RGB")
            img = img.resize((IMG_SIZE, IMG_SIZE))
            img = np.array(img) / 255.0
            img = np.expand_dims(img, axis=0)

            # Predict
            pred = model.predict(img)
            predicted_class = np.argmax(pred)
            prediction = class_names[predicted_class]
            confidence = round(float(np.max(pred)) * 100, 2)

            img_path = path

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        img_path=img_path
    )

if __name__ == "__main__":
    app.run(debug=True)
