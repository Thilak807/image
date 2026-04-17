import os
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

from flask import Blueprint, current_app, redirect, request, send_file, send_from_directory, url_for
from werkzeug.utils import secure_filename


download_bp = Blueprint("download", __name__)


@download_bp.route("/download/<kind>/<filename>", methods=["GET"])
def download(kind, filename):
    if kind not in {"restored", "edge"}:
        return redirect(url_for("main.index"))

    safe_name = secure_filename(filename)
    return send_from_directory(current_app.config["OUTPUT_FOLDER"], safe_name, as_attachment=True)


@download_bp.route("/download-all", methods=["POST"])
def download_all():
    restored_file = secure_filename(request.form.get("restored_file", ""))
    edge_file = secure_filename(request.form.get("edge_file", ""))

    if not restored_file or not edge_file:
        return redirect(url_for("main.index"))

    restored_path = os.path.join(current_app.config["OUTPUT_FOLDER"], restored_file)
    edge_path = os.path.join(current_app.config["OUTPUT_FOLDER"], edge_file)

    if not os.path.exists(restored_path) or not os.path.exists(edge_path):
        return redirect(url_for("main.index"))

    zip_buffer = BytesIO()
    with ZipFile(zip_buffer, "w", ZIP_DEFLATED) as zip_file:
        zip_file.write(restored_path, arcname=restored_file)
        zip_file.write(edge_path, arcname=edge_file)

    zip_buffer.seek(0)
    return send_file(
        zip_buffer,
        mimetype="application/zip",
        as_attachment=True,
        download_name="processed_outputs.zip",
    )
