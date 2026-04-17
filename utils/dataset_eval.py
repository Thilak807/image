import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

from utils.edge_detection import detect_edges
from utils.metrics import calculate_metrics
from utils.preprocessing import resize_if_needed
from utils.restoration import apply_restoration

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

def compute_edge_scores(pred_edges, gt_edges):
    pred_bin = (pred_edges > 0).astype(np.uint8)
    gt_bin = (gt_edges > 0).astype(np.uint8)

    tp = int(np.sum((pred_bin == 1) & (gt_bin == 1)))
    fp = int(np.sum((pred_bin == 1) & (gt_bin == 0)))
    fn = int(np.sum((pred_bin == 0) & (gt_bin == 1)))

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = (2 * precision * recall) / (precision + recall + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)

    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "iou": round(float(iou), 4),
    }


def load_mat_boundary_map(mat_file):
    data = loadmat(str(mat_file))
    gt = data.get("groundTruth")
    if gt is None:
        raise ValueError(f"MAT file missing 'groundTruth': {mat_file}")

    # Merge multiple annotators via pixel-wise union.
    boundary_union = None
    for idx in range(gt.shape[1]):
        boundaries = gt[0, idx][0, 0]["Boundaries"]
        boundaries = (boundaries > 0).astype(np.uint8)
        if boundary_union is None:
            boundary_union = boundaries
        else:
            boundary_union = np.maximum(boundary_union, boundaries)

    return (boundary_union * 255).astype(np.uint8)


def find_gt_file(gt_split_dir, image_file):
    same_name = gt_split_dir / image_file.name
    if same_name.exists():
        return same_name

    for ext in VALID_EXTENSIONS:
        candidate = gt_split_dir / f"{image_file.stem}{ext}"
        if candidate.exists():
            return candidate

    mat_candidate = gt_split_dir / f"{image_file.stem}.mat"
    if mat_candidate.exists():
        return mat_candidate

    return None


def evaluate_split(dataset_root, split, restoration, edge_method, output_dir, model_path=None):
    images_dir = dataset_root / "images" / split
    gt_dir = dataset_root / "ground_truth" / split

    if not images_dir.exists() or not gt_dir.exists():
        raise FileNotFoundError(f"Missing split directories: {images_dir} or {gt_dir}")

    image_files = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in VALID_EXTENSIONS])
    if not image_files:
        raise ValueError(f"No image files found in {images_dir}")

    rows = []
    for image_file in image_files:
        gt_file = find_gt_file(gt_dir, image_file)
        if gt_file is None:
            continue

        noisy = cv2.imread(str(image_file))
        if noisy is None:
            continue

        gt_is_mat = gt_file.suffix.lower() == ".mat"
        clean = None if gt_is_mat else cv2.imread(str(gt_file))
        if not gt_is_mat and clean is None:
            continue

        noisy = resize_if_needed(noisy)

        restored, method_label, noise_profile = apply_restoration(noisy, restoration, model_path=model_path)
        edges, _ = detect_edges(restored, edge_method)

        if gt_is_mat:
            gt_edges = load_mat_boundary_map(gt_file)
            h = min(edges.shape[0], gt_edges.shape[0])
            w = min(edges.shape[1], gt_edges.shape[1])
            edge_scores = compute_edge_scores(edges[:h, :w], gt_edges[:h, :w])

            rows.append(
                {
                    "file": image_file.name,
                    "gt_file": gt_file.name,
                    "gt_type": "mat-boundary",
                    "method": method_label,
                    "noise_type": noise_profile["noise_type"],
                    "precision": edge_scores["precision"],
                    "recall": edge_scores["recall"],
                    "f1": edge_scores["f1"],
                    "iou": edge_scores["iou"],
                    "edge_density": round(float(np.mean(edges > 0)), 4),
                }
            )
        else:
            clean = resize_if_needed(clean)
            target_h = restored.shape[0]
            target_w = restored.shape[1]
            clean = cv2.resize(clean, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
            edges = edges[:target_h, :target_w]

            metrics = calculate_metrics(clean, restored, edges)

            rows.append(
                {
                    "file": image_file.name,
                    "gt_file": gt_file.name,
                    "gt_type": "image",
                    "method": method_label,
                    "noise_type": noise_profile["noise_type"],
                    "mse": metrics["mse"],
                    "psnr": metrics["psnr"],
                    "ssim": metrics["ssim"],
                    "edge_density": metrics["edge_density"],
                }
            )

    if not rows:
        raise ValueError(f"No matched image-ground_truth pairs found in split '{split}'")

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{split}_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    gt_type = rows[0]["gt_type"]
    summary = {
        "split": split,
        "count": len(rows),
        "gt_type": gt_type,
        "restoration_requested": restoration,
        "edge_method": edge_method,
        "avg_edge_density": round(float(np.mean([r["edge_density"] for r in rows])), 4),
        "csv": str(csv_path),
    }

    if gt_type == "mat-boundary":
        summary.update(
            {
                "avg_precision": round(float(np.mean([r["precision"] for r in rows])), 4),
                "avg_recall": round(float(np.mean([r["recall"] for r in rows])), 4),
                "avg_f1": round(float(np.mean([r["f1"] for r in rows])), 4),
                "avg_iou": round(float(np.mean([r["iou"] for r in rows])), 4),
            }
        )
    else:
        summary.update(
            {
                "avg_mse": round(float(np.mean([r["mse"] for r in rows])), 4),
                "avg_psnr": round(float(np.mean([r["psnr"] for r in rows])), 4),
                "avg_ssim": round(float(np.mean([r["ssim"] for r in rows])), 4),
            }
        )

    summary_path = output_dir / f"{split}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate restoration quality on dataset splits")
    parser.add_argument("--dataset-root", required=True, help="Path containing images/ and ground_truth/")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Dataset split")
    parser.add_argument(
        "--restoration",
        default="auto",
        choices=["auto", "adaptive", "gaussian", "median", "nlm", "ai"],
        help="Restoration method",
    )
    parser.add_argument("--edge", default="canny", choices=["canny", "adaptive"], help="Edge detector")
    parser.add_argument("--out", default="static/outputs/eval", help="Output folder for metrics")
    parser.add_argument(
        "--model-path",
        default="models/weights/adaptive_mapping.json",
        help="Learned mapping JSON used by auto mode",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    output_dir = Path(args.out).resolve()

    summary = evaluate_split(
        dataset_root,
        args.split,
        args.restoration,
        args.edge,
        output_dir,
        model_path=args.model_path,
    )
    print("Evaluation complete")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
