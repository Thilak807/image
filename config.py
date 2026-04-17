import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key")
    UPLOAD_FOLDER = str(BASE_DIR / "static" / "uploads")
    OUTPUT_FOLDER = str(BASE_DIR / "static" / "outputs")
    ADAPTIVE_MODEL_PATH = str(BASE_DIR / "models" / "weights" / "adaptive_mapping.json")
    DEBLURGAN_REPO_PATH = os.environ.get("DEBLURGAN_REPO_PATH", str(BASE_DIR / "DeblurGANv2"))
    DEBLURGAN_WEIGHTS_PATH = os.environ.get(
        "DEBLURGAN_WEIGHTS_PATH",
        str(BASE_DIR / "DeblurGANv2" / "pretrained" / "fpn_mobilenet.h5"),
    )
    DEBLURGAN_DEVICE = os.environ.get("DEBLURGAN_DEVICE", "auto")
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tiff", "webp"}
