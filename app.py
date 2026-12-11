# FloodLens - AI Flood Risk Detector 

import os
import uuid
import sqlite3
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from ultralytics import YOLO

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
DATABASE = "floodlens.db"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

# Load pretrained YOLO model
print("Loading FloodLens AI model...")
model = YOLO("yolov8n.pt")
print("AI model loaded!")


def init_database():
    conn = sqlite3.connect(DATABASE)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            water_ratio REAL,
            risk_score INTEGER,
            risk_level TEXT,
            vehicle_count INTEGER,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


init_database()


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def detect_water(image):
    """
    Experimental road-water candidate detector.

    Uses color and local texture heuristics.
    This is NOT a trained water segmentation model.
    """

    height, width = image.shape[:2]

    # Focus on lower portion of the image (road region)
    roi = image[int(height * 0.45):, :]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Candidate low-saturation reflective regions
    color_mask = cv2.inRange(
        hsv,
        np.array([0, 0, 45]),
        np.array([180, 115, 225])
    )

    # Water can appear relatively smooth in an image
    texture = cv2.Laplacian(gray, cv2.CV_64F)
    texture = np.abs(texture)

    smooth_mask = np.uint8(texture < 22) * 255

    # Combine candidate color and texture masks
    mask = cv2.bitwise_and(color_mask, smooth_mask)

    # Remove tiny noisy regions
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    water_pixels = cv2.countNonZero(mask)
    total_pixels = roi.shape[0] * roi.shape[1]

    water_ratio = water_pixels / max(total_pixels, 1)

    # Return the estimated water region mask and ratio
    return mask, water_ratio, int(height * 0.45)


def analyze_image(image):
    # YOLO object detection
    results = model(image, verbose=False)

    vehicle_classes = {
        "car", "bus", "truck", "motorcycle"
    }

    vehicles = []

    annotated = image.copy()

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            label = model.names[class_id]

            if confidence < 0.35:
                continue

            if label in vehicle_classes:
                vehicles.append(label)

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated,
                f"{label} {confidence:.2f}",
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

    # Water candidate detection
    mask, water_ratio, roi_start = detect_water(image)

    # Overlay candidate water regions in blue
    roi = annotated[roi_start:, :]
    colored_mask = np.zeros_like(roi)
    colored_mask[:, :] = (255, 80, 0)

    water_pixels = mask > 0

    roi[water_pixels] = cv2.addWeighted(
        roi[water_pixels],
        0.55,
        colored_mask[water_pixels],
        0.45,
        0
    )

    # Experimental risk score
    water_score = min(water_ratio / 0.35, 1.0) * 85

    vehicle_score = min(len(vehicles) * 3, 15)

    risk_score = int(
        min(water_score + vehicle_score, 100)
    )

    if risk_score >= 65:
        risk_level = "HIGH"
        color = (0, 0, 255)
    elif risk_score >= 35:
        risk_level = "MEDIUM"
        color = (0, 165, 255)
    else:
        risk_level = "LOW"
        color = (0, 200, 0)

    cv2.putText(
        annotated,
        f"FloodLens Risk: {risk_level} ({risk_score}%)",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    return annotated, {
        "water_ratio": round(water_ratio * 100, 2),
        "risk_score": risk_score,
        "risk_level": risk_level,
        "vehicle_count": len(vehicles),
        "vehicles": vehicles
    }


@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    image_url = None
    error = None

    if request.method == "POST":

        if "image" not in request.files:
            error = "Please select an image."
            return render_template(
                "index.html",
                error=error
            )

        file = request.files["image"]

        if file.filename == "":
            error = "No image selected."
            return render_template(
                "index.html",
                error=error
            )

        if not allowed_file(file.filename):
            error = "Please upload JPG, PNG or WEBP."
            return render_template(
                "index.html",
                error=error
            )

        filename = secure_filename(file.filename)

        if not filename:
            error = "Invalid filename."
            return render_template(
                "index.html",
                error=error
            )

        unique_id = uuid.uuid4().hex[:10]

        input_name = unique_id + "_" + filename
        output_name = unique_id + "_result.jpg"

        input_path = os.path.join(
            UPLOAD_FOLDER, input_name
        )

        output_path = os.path.join(
            RESULT_FOLDER, output_name
        )

        file.save(input_path)

        image = cv2.imread(input_path)

        if image is None:
            error = "Could not read the uploaded image."
            return render_template(
                "index.html",
                error=error
            )

        try:
            annotated, result = analyze_image(image)

            cv2.imwrite(output_path, annotated)

            image_url = "/" + output_path.replace("\\", "/")

            conn = sqlite3.connect(DATABASE)

            conn.execute("""
                INSERT INTO detections
                (filename, water_ratio, risk_score,
                 risk_level, vehicle_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                filename,
                result["water_ratio"],
                result["risk_score"],
                result["risk_level"],
                result["vehicle_count"],
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ))

            conn.commit()
            conn.close()

        except Exception as e:
            app.logger.exception("Image analysis failed")
            error = "AI analysis failed. Check the server terminal."

    return render_template(
        "index.html",
        result=result,
        image_url=image_url,
        error=error
    )


@app.route("/history")
def history():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row

    records = conn.execute(
        "SELECT * FROM detections ORDER BY id DESC LIMIT 20"
    ).fetchall()

    conn.close()

    return render_template(
        "index.html",
        history=records
    )


if __name__ == "__main__":
    app.run(debug=True)
