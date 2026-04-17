import cv2
import numpy as np


def _ssim(original_gray, restored_gray):
    """Compute SSIM without external dependencies."""
    x = original_gray.astype(np.float64)
    y = restored_gray.astype(np.float64)

    # Use constants for 8-bit grayscale images.
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x_sq
    sigma_y_sq = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y_sq
    sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy

    numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)

    # Numerical guard for very flat/constant images.
    denominator = np.maximum(denominator, 1e-12)
    ssim_map = numerator / denominator
    return float(np.mean(ssim_map))


def _to_gray(image):
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def calculate_metrics(original_gray, restored_gray, edges):
    """Compute quality and edge metrics for report and UI."""
    original_gray = _to_gray(original_gray)
    restored_gray = _to_gray(restored_gray)

    mse = float(np.mean((original_gray.astype(np.float32) - restored_gray.astype(np.float32)) ** 2))
    psnr = float(cv2.PSNR(original_gray, restored_gray))
    ssim = _ssim(original_gray, restored_gray)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)

    return {
        "mse": round(mse, 4),
        "psnr": round(psnr, 2),
        "ssim": round(ssim, 4),
        "edge_density": round(edge_density, 4),
    }
