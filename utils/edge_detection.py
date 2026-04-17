import cv2
import numpy as np


def _clamp_int(value, low, high):
    return int(max(low, min(high, int(value))))


def detect_edges(restored_image, edge_method, tuning=None):
    """Detect edges with optional tuning for Canny/adaptive threshold."""
    tuning = tuning or {}
    if len(restored_image.shape) == 3:
        gray = cv2.cvtColor(restored_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = restored_image

    if edge_method == "adaptive":
        block_size = _clamp_int(tuning.get("adaptive_block_size", 11), 3, 51)
        if block_size % 2 == 0:
            block_size += 1
        c_value = _clamp_int(tuning.get("adaptive_c", 2), -20, 20)
        return (
            cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                block_size,
                c_value,
            ),
            f"adaptive-threshold(block={block_size},c={c_value})",
        )

    sigma = float(tuning.get("canny_sigma", 0.33))
    sigma = max(0.1, min(0.8, sigma))

    median_intensity = float(np.median(gray))
    auto_lower = int(max(0, (1.0 - sigma) * median_intensity))
    auto_upper = int(min(255, (1.0 + sigma) * median_intensity))

    lower = tuning.get("canny_lower")
    upper = tuning.get("canny_upper")

    lower = auto_lower if lower is None else _clamp_int(lower, 0, 255)
    upper = auto_upper if upper is None else _clamp_int(upper, 0, 255)

    if lower >= upper:
        upper = min(255, lower + 1)

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.Canny(blurred, lower, upper), f"canny({lower},{upper},sigma={sigma:.2f})"
