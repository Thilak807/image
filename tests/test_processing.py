import json

import cv2
import numpy as np

from utils.adaptive import choose_auto_restoration_method, estimate_noise_profile
from utils.metrics import calculate_metrics
from utils.restoration import apply_restoration
from utils.train_adaptive_model import train_adaptive_mapping


def test_noise_profile_shape():
    img = np.zeros((64, 64), dtype=np.uint8)
    profile = estimate_noise_profile(img)
    assert "noise_type" in profile
    assert "variance" in profile


def test_metrics_keys_present():
    original = np.zeros((32, 32), dtype=np.uint8)
    restored = np.zeros((32, 32), dtype=np.uint8)
    edges = np.zeros((32, 32), dtype=np.uint8)

    metrics = calculate_metrics(original, restored, edges)
    assert set(["mse", "psnr", "ssim", "edge_density"]).issubset(metrics.keys())


def test_choose_auto_uses_learned_mapping(tmp_path):
    model_path = tmp_path / "adaptive_mapping.json"
    model_path.write_text(
        json.dumps(
            {
                "bucket_map": {
                    "noise_low__blur_low": {
                        "best_method": "gaussian",
                        "count": 3,
                        "method_votes": {"gaussian": 3},
                    }
                },
                "global_best_method": "median",
            }
        ),
        encoding="utf-8",
    )

    profile = {
        "variance": 100.0,
        "laplacian_var": 300.0,
        "impulse_ratio": 0.0,
        "noise_level": "low",
        "blur_level": "low",
    }

    method, label = choose_auto_restoration_method(profile, model_path=model_path)
    assert method == "gaussian"
    assert label.startswith("auto->learned")


def test_train_adaptive_mapping_writes_model(tmp_path):
    blurred_dir = tmp_path / "blurred"
    sharp_dir = tmp_path / "sharp"
    blurred_dir.mkdir()
    sharp_dir.mkdir()

    base = np.full((64, 64), 120, dtype=np.uint8)
    base[16:48, 16:48] = 220

    sharp = base
    blurred = cv2.GaussianBlur(base, (7, 7), 0)

    cv2.imwrite(str(sharp_dir / "sample.png"), sharp)
    cv2.imwrite(str(blurred_dir / "sample.png"), blurred)

    model_path = tmp_path / "out" / "adaptive_mapping.json"
    details_csv = tmp_path / "out" / "details.csv"
    learned = train_adaptive_mapping(blurred_dir, sharp_dir, model_path, details_csv)

    assert model_path.exists()
    assert details_csv.exists()
    assert learned["samples"] == 1
    assert "bucket_map" in learned


def test_restoration_preserves_color_channels():
    color = np.zeros((32, 32, 3), dtype=np.uint8)
    color[:, :, 1] = 120

    restored, method_label, _ = apply_restoration(color, "gaussian", tuning={"hd_scale": 1.0})

    assert restored.ndim == 3
    assert restored.shape[2] == 3
    assert isinstance(method_label, str)
