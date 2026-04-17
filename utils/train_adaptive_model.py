import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from utils.adaptive import estimate_noise_profile, profile_to_bucket


VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
METHODS = ("gaussian", "median", "nlm")


def _apply_method(gray_image, method):
    if method == "gaussian":
        return cv2.GaussianBlur(gray_image, (5, 5), 0)
    if method == "median":
        return cv2.medianBlur(gray_image, 5)
    if method == "nlm":
        return cv2.fastNlMeansDenoising(gray_image, None, 10, 7, 21)
    raise ValueError(f"Unsupported method: {method}")


def _mse_psnr(target_gray, restored_gray):
    mse = float(np.mean((target_gray.astype(np.float32) - restored_gray.astype(np.float32)) ** 2))
    psnr = float(cv2.PSNR(target_gray, restored_gray))
    return mse, psnr


def _find_target(blurred_file, sharp_dir):
    direct = sharp_dir / blurred_file.name
    if direct.exists():
        return direct

    for ext in VALID_EXTENSIONS:
        candidate = sharp_dir / f"{blurred_file.stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def _load_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return image


def train_adaptive_mapping(blurred_dir, sharp_dir, model_path, details_csv=None):
    blurred_dir = Path(blurred_dir).resolve()
    sharp_dir = Path(sharp_dir).resolve()
    model_path = Path(model_path).resolve()

    if not blurred_dir.exists() or not sharp_dir.exists():
        raise FileNotFoundError("Both blurred and sharp directories must exist")

    files = sorted([p for p in blurred_dir.iterdir() if p.suffix.lower() in VALID_EXTENSIONS])
    if not files:
        raise ValueError(f"No blurred images found in {blurred_dir}")

    rows = []
    bucket_votes = defaultdict(Counter)
    bucket_psnr = defaultdict(lambda: defaultdict(list))
    global_votes = Counter()

    for blurred_file in files:
        sharp_file = _find_target(blurred_file, sharp_dir)
        if sharp_file is None:
            continue

        blurred_gray = _load_gray(blurred_file)
        sharp_gray = _load_gray(sharp_file)
        if blurred_gray is None or sharp_gray is None:
            continue

        h = min(blurred_gray.shape[0], sharp_gray.shape[0])
        w = min(blurred_gray.shape[1], sharp_gray.shape[1])
        blurred_gray = blurred_gray[:h, :w]
        sharp_gray = sharp_gray[:h, :w]

        profile = estimate_noise_profile(blurred_gray)
        bucket = profile_to_bucket(profile)

        method_scores = {}
        for method in METHODS:
            restored = _apply_method(blurred_gray, method)
            mse, psnr = _mse_psnr(sharp_gray, restored)
            method_scores[method] = {"mse": mse, "psnr": psnr}

        # Select best by highest PSNR, tie-breaker by lower MSE.
        best_method = max(METHODS, key=lambda m: (method_scores[m]["psnr"], -method_scores[m]["mse"]))
        global_votes[best_method] += 1
        bucket_votes[bucket][best_method] += 1

        for method in METHODS:
            bucket_psnr[bucket][method].append(method_scores[method]["psnr"])

        rows.append(
            {
                "file": blurred_file.name,
                "target": sharp_file.name,
                "bucket": bucket,
                "noise_level": profile["noise_level"],
                "blur_level": profile["blur_level"],
                "variance": round(profile["variance"], 4),
                "laplacian_var": round(profile["laplacian_var"], 4),
                "gaussian_mse": round(method_scores["gaussian"]["mse"], 4),
                "gaussian_psnr": round(method_scores["gaussian"]["psnr"], 4),
                "median_mse": round(method_scores["median"]["mse"], 4),
                "median_psnr": round(method_scores["median"]["psnr"], 4),
                "nlm_mse": round(method_scores["nlm"]["mse"], 4),
                "nlm_psnr": round(method_scores["nlm"]["psnr"], 4),
                "best_method": best_method,
            }
        )

    if not rows:
        raise ValueError("No valid blurred/sharp pairs found")

    bucket_map = {}
    for bucket, counts in bucket_votes.items():
        best_method = counts.most_common(1)[0][0]
        avg_psnr = {
            method: round(float(np.mean(bucket_psnr[bucket][method])), 4)
            for method in METHODS
            if bucket_psnr[bucket][method]
        }
        bucket_map[bucket] = {
            "best_method": best_method,
            "count": int(sum(counts.values())),
            "method_votes": dict(counts),
            "avg_psnr": avg_psnr,
        }

    learned = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "blurred_dir": str(blurred_dir),
        "sharp_dir": str(sharp_dir),
        "methods": list(METHODS),
        "samples": len(rows),
        "global_best_method": global_votes.most_common(1)[0][0],
        "global_votes": dict(global_votes),
        "bucket_map": bucket_map,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps(learned, indent=2), encoding="utf-8")

    if details_csv:
        details_csv = Path(details_csv).resolve()
        details_csv.parent.mkdir(parents=True, exist_ok=True)
        with details_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return learned


def main():
    parser = argparse.ArgumentParser(description="Train adaptive restoration mapping from blurred/sharp image pairs")
    parser.add_argument("--blurred-dir", required=True, help="Directory of blurred/noisy inputs")
    parser.add_argument("--sharp-dir", required=True, help="Directory of target sharp images")
    parser.add_argument(
        "--model-out",
        default="models/weights/adaptive_mapping.json",
        help="Output JSON path for learned mapping",
    )
    parser.add_argument(
        "--details-csv",
        default="static/outputs/eval/train_results.csv",
        help="Optional per-image metrics CSV",
    )
    args = parser.parse_args()

    learned = train_adaptive_mapping(
        blurred_dir=args.blurred_dir,
        sharp_dir=args.sharp_dir,
        model_path=args.model_out,
        details_csv=args.details_csv,
    )
    print("Adaptive mapping training complete")
    print(json.dumps(learned, indent=2))


if __name__ == "__main__":
    main()