import cv2
import numpy as np

from utils.adaptive import choose_auto_restoration_method, estimate_noise_profile
from utils.deblurgan import deblurgan_restore


def _clamp_int(value, low, high):
    return int(max(low, min(high, int(value))))


def _clamp_float(value, low, high):
    return float(max(low, min(high, float(value))))


def _apply_unsharp(image, amount=0.3, sigma=1.1):
    """Apply a mild unsharp mask to improve local contrast without harsh artifacts."""
    amount = _clamp_float(amount, 0.0, 1.2)
    sigma = _clamp_float(sigma, 0.5, 2.5)

    if amount <= 0.0:
        return image

    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def _apply_strong_sharpen_kernel(image, strength=1.0):
    """Apply explicit sharpening kernel to recover edge crispness."""
    strength = _clamp_float(strength, 0.0, 1.5)
    if strength <= 0.0:
        return image

    center = 5.0 + (0.4 * strength)
    kernel = np.array(
        [
            [0.0, -1.0, 0.0],
            [-1.0, center, -1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )
    sharpened = cv2.filter2D(image, -1, kernel)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def _apply_deblur_boost(image, amount=0.55):
    """Apply controlled sharpening that avoids brightness blowout."""
    amount = _clamp_float(amount, 0.0, 0.8)
    if amount <= 0.0:
        return image

    # Safe unsharp style: addWeighted(img, 1.2, blur, -0.2, 0)
    alpha = 1.15 + (0.1 * amount)
    blur = cv2.GaussianBlur(image, (5, 5), 0)
    boosted = cv2.addWeighted(image, alpha, blur, 1.0 - alpha, 0)
    return np.clip(boosted, 0, 255).astype(np.uint8)


def _upscale_image(image, scale=1.0):
    scale = _clamp_float(scale, 1.0, 2.0)
    if scale <= 1.0:
        return image, 1.0

    h, w = image.shape[:2]
    new_size = (int(round(w * scale)), int(round(h * scale)))
    upscaled = cv2.resize(image, new_size, interpolation=cv2.INTER_LANCZOS4)
    return upscaled, scale


def _should_keep_original(original_bgr, candidate_bgr):
    """Return True when restoration likely harms perceptual quality."""
    original_gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
    candidate_gray = cv2.cvtColor(candidate_bgr, cv2.COLOR_BGR2GRAY)

    if candidate_gray.shape != original_gray.shape:
        candidate_gray = cv2.resize(
            candidate_gray,
            (original_gray.shape[1], original_gray.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    lap_before = float(cv2.Laplacian(original_gray, cv2.CV_64F).var())
    lap_after = float(cv2.Laplacian(candidate_gray, cv2.CV_64F).var())

    std_before = float(original_gray.std())
    std_after = float(candidate_gray.std())
    mad = float(np.mean(np.abs(original_gray.astype(np.float32) - candidate_gray.astype(np.float32))))

    # Guard 1: Strong detail loss with no meaningful noise reduction.
    if lap_after < 0.58 * max(lap_before, 1.0) and std_after > 0.94 * max(std_before, 1.0):
        return True

    # Guard 2: Low-noise images should not be altered heavily.
    if std_before < 30.0 and mad > 9.0 and lap_after < 0.85 * max(lap_before, 1.0):
        return True

    return False


def apply_restoration(input_image, requested_method, model_path=None, tuning=None):
    """Apply selected denoising strategy on color image and return metadata."""
    tuning = tuning or {}
    if len(input_image.shape) == 2:
        color_image = cv2.cvtColor(input_image, cv2.COLOR_GRAY2BGR)
    else:
        color_image = input_image

    analysis_gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
    noise_profile = estimate_noise_profile(analysis_gray)
    gray_variance = float(np.var(analysis_gray))
    method = requested_method
    method_label = requested_method

    if requested_method in {"auto", "adaptive"}:
        method, method_label = choose_auto_restoration_method(noise_profile, model_path=model_path)

    skip_clear_images = bool(tuning.get("skip_clear_images", True))
    force_restore = bool(tuning.get("force_restore", False))
    clarity_threshold = float(tuning.get("clarity_variance_threshold", 1000.0))
    if skip_clear_images and (not force_restore) and gray_variance > clarity_threshold:
        restored = color_image.copy()
        hd_scale = _clamp_float(tuning.get("hd_scale", 1.0), 1.0, 2.0)
        restored, applied_scale = _upscale_image(restored, scale=hd_scale)
        method_label = (
            f"{method_label}|clear-image-skip(var={gray_variance:.2f},thr={clarity_threshold:.2f})"
            f"|scale={applied_scale:.2f}x"
        )
        return restored, method_label, noise_profile

    strength = float(tuning.get("strength", 0.95))
    strength = max(0.6, min(1.6, strength))

    if method == "gaussian":
        if strength <= 1.0:
            ksize = 3
        elif strength <= 1.35:
            ksize = 5
        else:
            ksize = 7
        restored = cv2.GaussianBlur(color_image, (ksize, ksize), 0)
        method_label = f"{method_label}-k{ksize}"
    elif method == "median":
        if strength <= 1.0:
            ksize = 3
        elif strength <= 1.3:
            ksize = 5
        else:
            ksize = 7
        restored = cv2.medianBlur(color_image, ksize)
        method_label = f"{method_label}-k{ksize}"
    elif method in {"nlm", "ai"}:
        if method == "ai":
            ai_image, ai_label, ai_ok = deblurgan_restore(
                color_image,
                repo_path=tuning.get("deblurgan_repo_path", "DeblurGANv2"),
                weights_path=tuning.get("deblurgan_weights_path", "DeblurGANv2/pretrained/fpn_mobilenet.h5"),
                requested_device=tuning.get("deblurgan_device", "auto"),
            )
            if ai_ok:
                restored = ai_image
                method_label = ai_label
            else:
                base_h = int(noise_profile["std_dev"] * 0.6)
                h = _clamp_int(base_h * strength, 2, 8)
                restored = cv2.fastNlMeansDenoisingColored(color_image, None, h, h, 7, 21)
                method_label = f"ai-fallback->{ai_label}->nlm(h={h})"
        else:
            base_h = int(noise_profile["std_dev"] * 0.6)
            h = _clamp_int(base_h * strength, 2, 8)
            restored = cv2.fastNlMeansDenoisingColored(color_image, None, h, h, 7, 21)
            method_label = f"nlm(h={h})"
    elif method == "adaptive":
        sigma_color = _clamp_int((noise_profile["std_dev"] * 1.7) * strength, 25, 100)
        sigma_space = _clamp_int((24 + noise_profile["variance"] / 90) * strength, 20, 80)
        restored = cv2.bilateralFilter(color_image, 9, sigma_color, sigma_space)
        method_label = f"adaptive-bilateral(sc={sigma_color},ss={sigma_space})"
    else:
        restored = cv2.GaussianBlur(color_image, (5, 5), 0)
        method_label = "fallback-gaussian"

    blur_boost = {"low": 0.0, "medium": 0.03, "high": 0.06}.get(noise_profile.get("blur_level"), 0.0)
    deblur_base = {"low": 0.08, "medium": 0.16, "high": 0.25}.get(noise_profile.get("blur_level"), 0.1)
    enhancement_level = str(tuning.get("enhancement_level", "high")).lower()
    level_factor = {"balanced": 0.95, "high": 1.0, "extreme": 1.1}.get(enhancement_level, 1.0)

    # Mild smoothing before controlled sharpen to stabilize noisy textures.
    restored = cv2.GaussianBlur(restored, (5, 5), 0)

    deblur_amount = _clamp_float((tuning.get("deblur_boost", 0.2) + deblur_base) * level_factor, 0.0, 0.8)
    restored = _apply_deblur_boost(restored, amount=deblur_amount)

    strong_sharpen_mode = bool(tuning.get("strong_sharpen_mode", False))
    if strong_sharpen_mode:
        kernel_strength = {"balanced": 0.6, "high": 0.8, "extreme": 1.0}.get(enhancement_level, 0.8)
        restored = _apply_strong_sharpen_kernel(restored, strength=kernel_strength)

    sharpen_amount = _clamp_float((tuning.get("sharpen_amount", 0.2) + blur_boost) * level_factor, 0.0, 0.35)
    sharpen_sigma = _clamp_float(tuning.get("sharpen_sigma", 1.0), 0.5, 2.5)
    restored = _apply_unsharp(restored, amount=sharpen_amount, sigma=sharpen_sigma)

    use_quality_guard = bool(tuning.get("quality_guard", False))
    if use_quality_guard and _should_keep_original(color_image, restored):
        restored = color_image.copy()
        method_label = f"{method_label}|quality-guard:kept-original"

    hd_scale = _clamp_float(tuning.get("hd_scale", 1.0), 1.0, 2.0)
    restored, applied_scale = _upscale_image(restored, scale=hd_scale)

    method_label = (
        f"{method_label}|deblur(a={deblur_amount:.2f})"
        f"|strong_sharpen={str(strong_sharpen_mode).lower()}"
        f"|unsharp(a={sharpen_amount:.2f},s={sharpen_sigma:.2f})"
        f"|level={enhancement_level}"
        f"|scale={applied_scale:.2f}x"
    )

    return restored, method_label, noise_profile
