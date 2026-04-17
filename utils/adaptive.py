import json
from pathlib import Path

import cv2
import numpy as np


DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "weights" / "adaptive_mapping.json"


def _bucketize(value, low_cutoff, high_cutoff):
    if value < low_cutoff:
        return "low"
    if value < high_cutoff:
        return "medium"
    return "high"


def estimate_noise_profile(gray_image):
    """Estimate rough noise and blur characteristics from grayscale image statistics."""
    variance = float(np.var(gray_image))
    std_dev = float(np.std(gray_image))
    impulse_ratio = float(np.mean((gray_image <= 5) | (gray_image >= 250)))
    laplacian_var = float(cv2.Laplacian(gray_image, cv2.CV_64F).var())

    if impulse_ratio > 0.08:
        noise_type = "salt-and-pepper"
    elif variance < 500:
        noise_type = "low gaussian-like"
    elif variance < 1500:
        noise_type = "moderate mixed"
    else:
        noise_type = "high mixed"

    # Lower Laplacian variance generally indicates stronger blur.
    if laplacian_var < 50:
        blur_level = "high"
    elif laplacian_var < 200:
        blur_level = "medium"
    else:
        blur_level = "low"

    return {
        "noise_type": noise_type,
        "variance": variance,
        "std_dev": std_dev,
        "impulse_ratio": impulse_ratio,
        "laplacian_var": laplacian_var,
        "noise_level": _bucketize(variance, 500, 1500),
        "blur_level": blur_level,
    }


def profile_to_bucket(noise_profile):
    """Convert profile values to a stable coarse bucket key."""
    noise_level = noise_profile.get("noise_level")
    if noise_level is None:
        noise_level = _bucketize(float(noise_profile.get("variance", 0.0)), 500, 1500)

    blur_level = noise_profile.get("blur_level")
    if blur_level is None:
        laplacian_var = float(noise_profile.get("laplacian_var", 0.0))
        if laplacian_var < 50:
            blur_level = "high"
        elif laplacian_var < 200:
            blur_level = "medium"
        else:
            blur_level = "low"

    return f"noise_{noise_level}__blur_{blur_level}"


def load_learned_mapping(model_path=None):
    """Load learned restoration mapping from JSON file if available."""
    source = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not source.exists():
        return None

    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None

    if not isinstance(payload, dict):
        return None
    if "bucket_map" not in payload or not isinstance(payload["bucket_map"], dict):
        return None
    return payload


def choose_auto_restoration_method(noise_profile, model_path=None):
    """Auto-select denoising method using learned mapping with heuristic fallback."""
    learned = load_learned_mapping(model_path)
    if learned is not None:
        bucket = profile_to_bucket(noise_profile)
        bucket_map = learned.get("bucket_map", {})
        bucket_entry = bucket_map.get(bucket)
        if isinstance(bucket_entry, dict):
            best_method = bucket_entry.get("best_method")
            if best_method in {"gaussian", "median", "nlm"}:
                return best_method, f"auto->learned:{best_method}"

        global_default = learned.get("global_best_method")
        if global_default in {"gaussian", "median", "nlm"}:
            return global_default, f"auto->learned-global:{global_default}"

    impulse_ratio = noise_profile["impulse_ratio"]
    variance = noise_profile["variance"]

    if impulse_ratio > 0.08:
        return "median", "auto->median"
    if variance < 500:
        return "nlm", "auto->nlm-soft"
    if variance < 1500:
        return "nlm", "auto->nlm"
    return "nlm", "auto->nlm"
