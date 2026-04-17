import os
import time
import uuid

import cv2
from flask import Blueprint, current_app, render_template, request, url_for
from werkzeug.utils import secure_filename

from utils.edge_detection import detect_edges
from utils.metrics import calculate_metrics
from utils.preprocessing import to_grayscale
from utils.restoration import apply_restoration


process_bp = Blueprint("process", __name__)


def _parse_int(value, low=None, high=None):
    if value is None or str(value).strip() == "":
        return None
    try:
        parsed = int(str(value).strip())
    except ValueError:
        return None
    if low is not None:
        parsed = max(low, parsed)
    if high is not None:
        parsed = min(high, parsed)
    return parsed


def _parse_float(value, low=None, high=None):
    if value is None or str(value).strip() == "":
        return None
    try:
        parsed = float(str(value).strip())
    except ValueError:
        return None
    if low is not None:
        parsed = max(low, parsed)
    if high is not None:
        parsed = min(high, parsed)
    return parsed


def allowed_file(filename):
    allowed_ext = current_app.config["ALLOWED_EXTENSIONS"]
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_ext


@process_bp.route("/process", methods=["POST"])
def process_image():
    start_time = time.perf_counter()

    uploaded = request.files.get("image")
    restoration_method = request.form.get("restoration", "auto").lower()
    edge_method = request.form.get("edge_method", "canny").lower()

    restoration_tuning = {
        "strength": _parse_float(request.form.get("restoration_strength"), 0.6, 1.6) or 0.95,
        "enhancement_level": request.form.get("enhancement_level", "balanced").lower(),
        "deblur_boost": 0.2,
        "strong_sharpen_mode": str(request.form.get("strong_sharpen_mode", "off")).lower() in {"on", "1", "true", "yes"},
        "force_restore": str(request.form.get("force_restore", "on")).lower() in {"on", "1", "true", "yes"},
        "sharpen_amount": _parse_float(request.form.get("sharpen_amount"), 0.0, 1.2) or 0.2,
        "sharpen_sigma": _parse_float(request.form.get("sharpen_sigma"), 0.5, 2.5) or 1.0,
        "hd_scale": _parse_float(request.form.get("hd_scale"), 1.0, 2.0) or 1.5,
        "quality_guard": False,
        "skip_clear_images": True,
        "clarity_variance_threshold": 1000.0,
        "deblurgan_repo_path": current_app.config.get("DEBLURGAN_REPO_PATH"),
        "deblurgan_weights_path": current_app.config.get("DEBLURGAN_WEIGHTS_PATH"),
        "deblurgan_device": current_app.config.get("DEBLURGAN_DEVICE", "auto"),
    }
    edge_tuning = {
        "canny_lower": _parse_int(request.form.get("canny_low"), 0, 255),
        "canny_upper": _parse_int(request.form.get("canny_high"), 0, 255),
        "canny_sigma": _parse_float(request.form.get("canny_sigma"), 0.1, 0.8) or 0.33,
        "adaptive_block_size": _parse_int(request.form.get("adaptive_block_size"), 3, 51) or 11,
        "adaptive_c": _parse_int(request.form.get("adaptive_c"), -20, 20) or 2,
    }

    if uploaded is None or uploaded.filename == "":
        return render_template("index.html", error="Please select an image file before processing.")

    if not allowed_file(uploaded.filename):
        return render_template("index.html", error="Unsupported file type. Use png, jpg, jpeg, bmp, tiff, or webp.")

    original_name = secure_filename(uploaded.filename)
    unique_id = uuid.uuid4().hex[:8]
    upload_filename = f"{unique_id}_{original_name}"
    upload_path = os.path.join(current_app.config["UPLOAD_FOLDER"], upload_filename)
    uploaded.save(upload_path)

    image = cv2.imread(upload_path)
    if image is None:
        return render_template("index.html", error="Could not read the uploaded image. Try another file.")

    gray = to_grayscale(image)

    restored, chosen_restoration, noise_profile = apply_restoration(
        image,
        restoration_method,
        model_path=current_app.config.get("ADAPTIVE_MODEL_PATH"),
        tuning=restoration_tuning,
    )
    edges, chosen_edge_method = detect_edges(restored, edge_method, tuning=edge_tuning)

    restored_filename = f"restored_{unique_id}_{original_name}"
    edge_filename = f"edges_{unique_id}_{original_name}"
    restored_path = os.path.join(current_app.config["OUTPUT_FOLDER"], restored_filename)
    edge_path = os.path.join(current_app.config["OUTPUT_FOLDER"], edge_filename)

    cv2.imwrite(restored_path, restored)
    cv2.imwrite(edge_path, edges)

    metrics_gray = gray
    if restored.shape[:2] != gray.shape[:2]:
        metrics_gray = cv2.resize(gray, (restored.shape[1], restored.shape[0]), interpolation=cv2.INTER_CUBIC)
    metrics = calculate_metrics(metrics_gray, restored, edges)
    processing_time_ms = (time.perf_counter() - start_time) * 1000.0

    processing_info = {
        "restoration": chosen_restoration,
        "edge_method": chosen_edge_method,
        "restoration_strength": restoration_tuning["strength"],
        "enhancement_level": restoration_tuning["enhancement_level"],
        "deblur_boost": restoration_tuning["deblur_boost"],
        "strong_sharpen_mode": restoration_tuning["strong_sharpen_mode"],
        "sharpen_amount": restoration_tuning["sharpen_amount"],
        "sharpen_sigma": restoration_tuning["sharpen_sigma"],
        "hd_scale": restoration_tuning["hd_scale"],
        "force_restore": restoration_tuning["force_restore"],
        "skip_clear_images": restoration_tuning["skip_clear_images"],
        "clarity_variance_threshold": restoration_tuning["clarity_variance_threshold"],
        "noise_type": noise_profile["noise_type"],
        "noise_variance": round(noise_profile["variance"], 2),
        "noise_std": round(noise_profile["std_dev"], 2),
        "original_size": f"{image.shape[1]}x{image.shape[0]}",
        "restored_size": f"{restored.shape[1]}x{restored.shape[0]}",
        "processing_time_ms": round(processing_time_ms, 2),
    }

    return render_template(
        "index.html",
        original_url=url_for("static", filename=f"uploads/{upload_filename}"),
        restored_url=url_for("static", filename=f"outputs/{restored_filename}"),
        edge_url=url_for("static", filename=f"outputs/{edge_filename}"),
        restored_file=restored_filename,
        edge_file=edge_filename,
        metrics=metrics,
        processing_info=processing_info,
    )
