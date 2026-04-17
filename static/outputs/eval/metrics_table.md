# Evaluation Summary Table

Method: auto restoration + canny edge
Ground truth: mat-boundary

| Split | Samples | Precision | Recall | F1 | IoU | Edge Density |
|---|---:|---:|---:|---:|---:|---:|
| Train | 200 | 0.2434 | 0.1600 | 0.1768 | 0.0981 | 0.0520 |
| Val | 100 | 0.2407 | 0.1666 | 0.1748 | 0.0967 | 0.0583 |
| Test | 200 | 0.2472 | 0.1604 | 0.1761 | 0.0975 | 0.0545 |

Notes:
- This dataset uses .mat boundary annotations, so edge-quality metrics are primary.
- MSE/PSNR/SSIM are computed when image-format ground truth is available.
