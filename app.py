
import os

# Limit TensorFlow and numerical-library resource usage.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import base64
import json
import threading
import uuid
import logging
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request
from tensorflow.keras.models import load_model
from werkzeug.exceptions import RequestEntityTooLarge

# Configure TensorFlow before loading the model.
try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    pass

cv2.setNumThreads(1)

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

UPLOAD_FOLDER = os.path.join("static", "uploads")
DATA_FOLDER = os.path.join("static", "data")
MODEL_PATH = os.path.join("model", "emotion_cnn_model.h5")
HISTORY_PATH = os.path.join(DATA_FOLDER, "training_history.json")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DATA_FOLDER, exist_ok=True)

EMOTION_LABELS = [
    "Angry", "Disgust", "Fear", "Happy",
    "Neutral", "Sad", "Surprise"
]

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

model = None
model_load_error = None

# Prevent simultaneous model predictions.
prediction_lock = threading.Lock()
stats_lock = threading.Lock()

dashboard_stats = {
    "total_predictions": 0,
    "counts": {label: 0 for label in EMOTION_LABELS},
    "recent_logs": []
}

if os.path.isfile(MODEL_PATH):
    try:
        model = load_model(MODEL_PATH, compile=False)
        app.logger.info("CNN model loaded successfully.")
    except Exception as exc:
        model_load_error = str(exc)
        app.logger.exception("CNN model loading failed.")
else:
    model_load_error = f"Model file not found: {MODEL_PATH}"


def is_allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def record_prediction(source, emotion, confidence):
    with stats_lock:
        dashboard_stats["total_predictions"] += 1
        dashboard_stats["counts"][emotion] += 1

        dashboard_stats["recent_logs"].insert(
            0,
            {
                "time": datetime.now().strftime("%H:%M:%S"),
                "source": source,
                "emotion": emotion,
                "confidence": round(float(confidence), 1)
            }
        )

        dashboard_stats["recent_logs"] = (
            dashboard_stats["recent_logs"][:20]
        )


def resize_image(image, max_width=640):
    height, width = image.shape[:2]

    if width > max_width:
        new_height = int(height * max_width / width)
        image = cv2.resize(
            image,
            (max_width, new_height),
            interpolation=cv2.INTER_AREA
        )

    return image


def predict_face_roi(gray_frame, x, y, w, h):
    roi = gray_frame[y:y + h, x:x + w]

    roi_resized = cv2.resize(
        roi, (48, 48), interpolation=cv2.INTER_AREA
    )

    roi_normalized = roi_resized.astype("float32") / 255.0

    roi_input = np.expand_dims(roi_normalized, axis=(0, -1))

    # Direct model call avoids the extra predict() overhead.
    with prediction_lock:
        probs = model(roi_input, training=False).numpy()[0]

    if len(probs) != len(EMOTION_LABELS):
        raise ValueError(
            f"Expected 7 model outputs, received {len(probs)}."
        )

    top_idx = int(np.argmax(probs))
    top_emotion = EMOTION_LABELS[top_idx]
    confidence = float(probs[top_idx] * 100.0)

    all_scores = {
        EMOTION_LABELS[i]: round(float(probs[i] * 100.0), 1)
        for i in range(len(EMOTION_LABELS))
    }

    return top_emotion, confidence, all_scores


def annotate_and_classify_image(image_bgr, source_name):
    image_bgr = resize_image(image_bgr, max_width=640)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(40, 40)
    )

    if len(faces) == 0:
        return None, []

    results = []

    for (x, y, w, h) in faces:
        emotion, confidence, scores = predict_face_roi(
            gray, x, y, w, h
        )

        record_prediction(source_name, emotion, confidence)

        cv2.rectangle(
            image_bgr,
            (x, y),
            (x + w, y + h),
            (16, 185, 129),
            2
        )

        cv2.putText(
            image_bgr,
            f"{emotion} ({confidence:.1f}%)",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (16, 185, 129),
            2
        )

        results.append({
            "box": [int(x), int(y), int(w), int(h)],
            "emotion": emotion,
            "confidence": round(confidence, 1),
            "scores": scores
        })

    return image_bgr, results


@app.errorhandler(RequestEntityTooLarge)
def handle_large_file(error):
    return jsonify({
        "error": "Image exceeds the 5 MB upload limit."
    }), 413


@app.errorhandler(Exception)
def handle_unexpected_error(error):
    app.logger.exception("Unexpected server error: %s", error)

    return jsonify({
        "error": "Internal server error. Check Render logs for details."
    }), 500


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health_check():
    return jsonify({
        "status": "ready" if model is not None else "model_missing",
        "model_loaded": model is not None,
        "message": "CNN model is loaded and ready."
        if model is not None else str(model_load_error)
    })


@app.route("/predict", methods=["POST"])
def predict_image():
    if model is None:
        return jsonify({"error": str(model_load_error)}), 503

    if "file" not in request.files:
        return jsonify({"error": "No image file received."}), 400

    file = request.files["file"]

    if not file or file.filename == "":
        return jsonify({"error": "Please select an image."}), 400

    if not is_allowed_file(file.filename):
        return jsonify({"error": "Unsupported image format."}), 400

    file_bytes = np.frombuffer(file.read(), np.uint8)

    if file_bytes.size == 0:
        return jsonify({"error": "Uploaded image is empty."}), 400

    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image is None:
        return jsonify({"error": "Could not decode uploaded image."}), 400

    annotated, results = annotate_and_classify_image(
        image, "Image Upload"
    )

    if annotated is None:
        return jsonify({
            "face_detected": False,
            "message": "No clear face detected."
        })

    filename = f"pred_{uuid.uuid4().hex[:12]}.jpg"
    output_path = os.path.join(UPLOAD_FOLDER, filename)

    if not cv2.imwrite(output_path, annotated):
        return jsonify({"error": "Could not save annotated image."}), 500

    return jsonify({
        "face_detected": True,
        "annotated_image_url": f"/static/uploads/{filename}",
        "primary_result": results[0],
        "all_faces": results
    })


@app.route("/predict_frame", methods=["POST"])
def predict_webcam_frame():
    try:
        if model is None:
            return jsonify({"error": str(model_load_error)}), 503

        payload = request.get_json(silent=True)

        if not isinstance(payload, dict):
            return jsonify({
                "error": "Invalid JSON request received."
            }), 400

        frame_data = payload.get("image")

        if not frame_data or not isinstance(frame_data, str):
            return jsonify({
                "error": "Missing webcam image frame."
            }), 400

        encoded = (
            frame_data.split(",", 1)[1]
            if "," in frame_data else frame_data
        )

        raw_bytes = base64.b64decode(encoded, validate=True)
        np_arr = np.frombuffer(raw_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({
                "error": "Failed to decode webcam frame."
            }), 400

        annotated, results = annotate_and_classify_image(
            frame, "Webcam"
        )

        if not results:
            return jsonify({
                "face_detected": False,
                "faces": [],
                "frame_width": int(annotated.shape[1] if annotated is not None else resize_image(frame).shape[1]),
                "frame_height": int(annotated.shape[0] if annotated is not None else resize_image(frame).shape[0])
            })

        return jsonify({
            "face_detected": True,
            "primary_result": results[0],
            "faces": results,
            "frame_width": int(annotated.shape[1]),
            "frame_height": int(annotated.shape[0])
        })

    except Exception as exc:
        app.logger.exception("Webcam prediction failed.")

        return jsonify({
            "error": f"Webcam prediction failed: {str(exc)}"
        }), 500


@app.route("/api/dashboard-stats")
def get_dashboard_stats():
    training_history = None

    if os.path.isfile(HISTORY_PATH):
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as file:
                training_history = json.load(file)
        except Exception:
            app.logger.exception("Could not read training history.")

    with stats_lock:
        return jsonify({
            "total_predictions": dashboard_stats["total_predictions"],
            "counts": dashboard_stats["counts"],
            "recent_logs": dashboard_stats["recent_logs"],
            "training_history": training_history
        })


@app.route("/api/reset-stats", methods=["POST"])
def reset_dashboard_stats():
    with stats_lock:
        dashboard_stats["total_predictions"] = 0
        dashboard_stats["counts"] = {
            label: 0 for label in EMOTION_LABELS
        }
        dashboard_stats["recent_logs"] = []

    return jsonify({"status": "reset"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
