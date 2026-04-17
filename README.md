# Adaptive Image Restoration and Edge Detection System

A Flask web application for image restoration, adaptive denoising, and edge detection with quantitative quality metrics.

## Features
- Upload and process images from a web UI
- Adaptive auto restoration (Gaussian / Median / Bilateral)
- Non-local means (NLM) denoising option
- Optional AI-assisted restoration with DeblurGAN-v2 (pretrained)
- Edge detection (Canny and adaptive threshold)
- Metrics: MSE, PSNR, SSIM, edge density
- Before/after slider comparison
- Download single outputs or ZIP bundle
- Dataset-trained adaptive mapping (noise/blur bucket -> best method)

## Project Structure
- app.py: Application entry point
- config.py: Core app settings
- routes/: Flask blueprints (main/process/download)
- utils/: Image processing modules
- templates/: Jinja templates
- static/: CSS, JS, uploads, outputs, assets
- models/: Optional AI model placeholders
- tests/: Basic tests for processing utilities

## Setup
1. Create and activate a virtual environment.
2. Install dependencies:
   pip install -r requirements.txt
3. Run the app:
   python app.py
4. Open:
   http://127.0.0.1:5000

## Optional: DeblurGAN-v2 Integration

This project includes an optional `AI-Assisted (DeblurGAN-v2)` restoration mode.

1. Install AI dependencies (if not already installed):

pip install torch torchvision pillow pyyaml

2. Clone DeblurGAN-v2 inside this project root:

git clone https://github.com/VITA-Group/DeblurGANv2

3. Download pretrained weights (for example `fpn_mobilenet.h5`) and place them in:

DeblurGANv2/pretrained/fpn_mobilenet.h5

4. (Optional) Override paths via environment variables:

- `DEBLURGAN_REPO_PATH`
- `DEBLURGAN_WEIGHTS_PATH`
- `DEBLURGAN_DEVICE` (`auto`, `cpu`, or `cuda`)

If DeblurGAN assets are missing, the app automatically falls back to NLM and shows the reason in the selected method label.

## Using Your Dataset (train/val/test)
If your dataset root contains this layout:

- images/train, images/val, images/test
- ground_truth/train, ground_truth/val, ground_truth/test

1. Train adaptive mapping from blurred/sharp pairs:

python -m utils.train_adaptive_model --blurred-dir "PATH_TO_BLURRED" --sharp-dir "PATH_TO_SHARP"

This creates:

- models/weights/adaptive_mapping.json
- static/outputs/eval/train_results.csv

2. Run batch evaluation (MSE/PSNR/SSIM) with learned auto selection:

python -m utils.dataset_eval --dataset-root "PATH_TO_DATASET" --split test --restoration auto --edge canny --model-path models/weights/adaptive_mapping.json

Output files are generated in:

- static/outputs/eval/test_results.csv
- static/outputs/eval/test_summary.json

If your ground truth files are .mat boundary annotations (for example BSDS-style), the script automatically switches to edge evaluation metrics:

- Precision
- Recall
- F1 score
- IoU

## Notes
- Uploaded and generated files are saved under static/uploads and static/outputs.
- In testing mode (uploaded image), auto restoration chooses the method from the learned mapping using estimated noise and blur levels.
- Add production secret and overrides in instance/config.py if needed.
