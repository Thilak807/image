import sys
from pathlib import Path

import cv2
import numpy as np


_MODEL_CACHE = {}


def _resolve_device(torch_module, requested_device):
    if requested_device and requested_device != "auto":
        return requested_device
    return "cuda" if torch_module.cuda.is_available() else "cpu"


def _load_model(repo_path, weights_path, requested_device="auto"):
    repo_path = Path(repo_path).resolve()
    weights_path = Path(weights_path).resolve()
    cache_key = (str(repo_path), str(weights_path), requested_device)
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    if not repo_path.exists():
        return None, f"repo-not-found:{repo_path}"
    if not weights_path.exists():
        return None, f"weights-not-found:{weights_path}"

    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    try:
        import torch
        import yaml
        from models.networks import get_generator
    except Exception as exc:
        return None, f"import-error:{exc}"

    config_path = repo_path / "config" / "config.yaml"
    if not config_path.exists():
        return None, f"config-not-found:{config_path}"

    with config_path.open("r", encoding="utf-8") as cfg:
        config = yaml.safe_load(cfg)

    model_cfg = config.get("model", {})
    try:
        model = get_generator(model_cfg)
    except Exception as exc:
        return None, f"generator-error:{exc}"

    device = _resolve_device(torch, requested_device)

    try:
        checkpoint = torch.load(str(weights_path), map_location=device)
    except Exception as exc:
        return None, f"weights-load-error:{exc}"

    state_dict = checkpoint.get("model") if isinstance(checkpoint, dict) else checkpoint
    if state_dict is None:
        return None, "state-dict-missing"

    try:
        model.load_state_dict(state_dict, strict=False)
        model.to(device)
        model.train(True)
    except Exception as exc:
        return None, f"model-init-error:{exc}"

    loaded = {"model": model, "torch": torch, "device": device}
    _MODEL_CACHE[cache_key] = loaded
    return loaded, f"loaded:{weights_path.name}:{device}"


def _preprocess_rgb(np_rgb):
    h, w = np_rgb.shape[:2]
    x = np_rgb.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5

    block_size = 32
    min_height = ((h + block_size - 1) // block_size) * block_size
    min_width = ((w + block_size - 1) // block_size) * block_size

    pad_h = max(0, min_height - h)
    pad_w = max(0, min_width - w)
    if pad_h > 0 or pad_w > 0:
        x = np.pad(x, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=0)

    x = np.transpose(x, (2, 0, 1))
    x = np.expand_dims(x, 0)
    return x, h, w


def _postprocess_rgb(output_tensor):
    x = output_tensor.detach().cpu().float().numpy()
    if x.ndim == 4:
        x = x[0]
    x = np.transpose(x, (1, 2, 0))
    x = ((x + 1.0) / 2.0) * 255.0
    return np.clip(x, 0, 255).astype(np.uint8)


def deblurgan_restore(image_bgr, repo_path, weights_path, requested_device="auto"):
    """Run DeblurGAN-v2 inference on a BGR image; return (image, label, ok)."""
    loaded, status = _load_model(repo_path, weights_path, requested_device=requested_device)
    if loaded is None:
        return image_bgr, f"ai-unavailable:{status}", False

    torch = loaded["torch"]
    model = loaded["model"]
    device = loaded["device"]

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    batch, h, w = _preprocess_rgb(rgb)

    with torch.no_grad():
        input_tensor = torch.from_numpy(batch).to(device)
        pred = model(input_tensor)
        if isinstance(pred, (list, tuple)):
            pred = pred[0]

    out_rgb = _postprocess_rgb(pred)[:h, :w, :]
    out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
    return out_bgr, f"deblurgan-v2:{device}", True
