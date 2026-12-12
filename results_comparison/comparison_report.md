# Dimensionality reduction comparison: BloodMNIST

Training 11,959 · validation 1,712 · test 3,421 images · 2,352 original features (28 × 28 × 3).

## Experiment 1: Reconstruction

### Reconstruction MSE (test set, lower is better)

| d | Reduction | PCA-EVD | PCA-SVD | Kernel PCA | ICA |
|---|---|---|---|---|---|
| 5 | 99.79% | 0.010884 | 0.010884 | 0.011023 | 0.010884 |
| 10 | 99.57% | 0.008683 | 0.008683 | 0.009040 | 0.008683 |
| 20 | 99.15% | 0.006188 | 0.006188 | 0.007043 | 0.006188 |
| 50 | 97.87% | 0.003537 | 0.003537 | 0.005624 | 0.003537 |
| 100 | 95.75% | 0.002025 | 0.002025 | 0.005258 | 0.002025 |
| 200 | 91.50% | 0.000926 | 0.000926 | 0.005139 | 0.000926 |
| 500 | 78.74% | 0.000122 | 0.000122 | 0.005116 | 0.000122 |

### Test variance reconstructed, % (same definition for all methods, higher is better)

| d | PCA-EVD | PCA-SVD | Kernel PCA | ICA |
|---|---|---|---|---|
| 5 | 47.17 | 47.17 | 46.50 | 47.17 |
| 10 | 57.85 | 57.85 | 56.12 | 57.85 |
| 20 | 69.97 | 69.97 | 65.81 | 69.97 |
| 50 | 82.83 | 82.83 | 72.70 | 82.83 |
| 100 | 90.17 | 90.17 | 74.48 | 90.17 |
| 200 | 95.51 | 95.51 | 75.05 | 95.51 |
| 500 | 99.41 | 99.41 | 75.17 | 99.41 |

### Each method's own explained variance, % (training set; not comparable across methods)

| d | PCA-EVD | PCA-SVD | Kernel PCA (kernel space) |
|---|---|---|---|
| 5 | 47.24 | 47.24 | 46.28 |
| 10 | 58.07 | 58.07 | 56.91 |
| 20 | 70.29 | 70.29 | 68.95 |
| 50 | 83.18 | 83.18 | 81.68 |
| 100 | 90.49 | 90.49 | 88.92 |
| 200 | 95.77 | 95.77 | 94.26 |
| 500 | 99.50 | 99.50 | 98.22 |

## Experiment 2: Classification

Test accuracy % (macro F1 %). Raw pixels = no dimensionality reduction.

### Indicator regression

| d | PCA-EVD | PCA-SVD | Kernel PCA | ICA |
|---|---|---|---|---|
| 5 | 49.37 (39.06) | 49.37 (39.06) | 49.40 (39.27) | 49.37 (39.06) |
| 10 | 51.33 (44.42) | 51.33 (44.42) | 51.21 (44.25) | 51.33 (44.42) |
| 20 | 59.11 (51.73) | 59.11 (51.73) | 59.19 (51.70) | 59.11 (51.73) |
| 50 | 61.65 (54.64) | 61.65 (54.64) | 62.29 (55.18) | 61.65 (54.64) |
| 100 | 66.30 (57.08) | 66.30 (57.08) | 68.08 (58.79) | 66.30 (57.08) |
| 200 | 72.93 (67.31) | 72.93 (67.31) | 77.67 (73.08) | 72.93 (67.31) |
| 500 | 74.42 (70.10) | 74.42 (70.10) | 82.17 (79.41) | 74.42 (70.10) |
| raw (2352) | 73.66 (70.14) | | | |

### Polynomial regression

| d | PCA-EVD | PCA-SVD | Kernel PCA | ICA |
|---|---|---|---|---|
| 5 | 63.40 (56.64) | 63.40 (56.64) | 63.61 (56.88) | 63.40 (56.64) |
| 10 | 66.91 (63.00) | 66.91 (63.00) | 67.03 (63.07) | 66.91 (63.00) |
| 20 | 74.16 (71.11) | 74.16 (71.11) | 74.39 (71.29) | 74.16 (71.11) |
| 50 | 81.73 (79.09) | 81.73 (79.09) | 81.88 (79.26) | 81.73 (79.09) |
| 100 | 77.08 (74.95) | 77.08 (74.95) | 79.04 (77.01) | 77.08 (74.94) |
| 200 | — | — | — | — |
| 500 | — | — | — | — |
| raw (2352) | not feasible | | | |

### LDA

| d | PCA-EVD | PCA-SVD | Kernel PCA | ICA |
|---|---|---|---|---|
| 5 | 63.14 (60.22) | 63.14 (60.22) | 62.93 (60.17) | 63.14 (60.22) |
| 10 | 63.37 (61.20) | 63.37 (61.20) | 63.05 (60.93) | 63.37 (61.20) |
| 20 | 66.94 (64.49) | 66.94 (64.49) | 67.06 (64.48) | 66.94 (64.49) |
| 50 | 69.37 (66.58) | 69.37 (66.58) | 69.31 (66.51) | 69.37 (66.58) |
| 100 | 75.53 (71.83) | 75.53 (71.83) | 75.91 (72.35) | 75.53 (71.83) |
| 200 | 79.28 (76.18) | 79.28 (76.18) | 80.50 (77.60) | 79.28 (76.18) |
| 500 | 80.42 (78.18) | 80.42 (78.18) | 83.92 (81.93) | 80.42 (78.18) |
| raw (2352) | 78.28 (76.07) | | | |

### QDA

| d | PCA-EVD | PCA-SVD | Kernel PCA | ICA |
|---|---|---|---|---|
| 5 | 67.99 (65.44) | 67.99 (65.44) | 68.08 (65.42) | 67.99 (65.44) |
| 10 | 69.37 (66.85) | 69.37 (66.85) | 69.19 (66.66) | 69.37 (66.85) |
| 20 | 76.03 (73.48) | 76.03 (73.48) | 75.94 (73.37) | 76.03 (73.48) |
| 50 | 78.31 (75.51) | 78.31 (75.51) | 78.46 (75.75) | 78.31 (75.51) |
| 100 | 81.50 (78.12) | 81.50 (78.12) | 82.20 (79.11) | 81.50 (78.12) |
| 200 | 84.10 (80.62) | 84.10 (80.62) | 84.36 (81.11) | 84.10 (80.62) |
| 500 | 67.90 (49.93) | 67.90 (49.93) | 72.20 (57.45) | 67.90 (49.93) |
| raw (2352) | 31.63 (15.25) | | | |

### K-means

| d | PCA-EVD | PCA-SVD | Kernel PCA | ICA |
|---|---|---|---|---|
| 5 | 53.20 (45.49) | 53.20 (45.49) | 53.17 (45.48) | 47.24 (35.57) |
| 10 | 52.50 (44.45) | 52.50 (44.45) | 55.13 (46.26) | 43.50 (34.13) |
| 20 | 55.45 (46.26) | 55.45 (46.26) | 55.16 (46.00) | 45.63 (33.85) |
| 50 | 55.63 (46.33) | 55.63 (46.33) | 55.63 (46.34) | 43.99 (37.05) |
| 100 | 55.77 (46.40) | 55.77 (46.40) | 55.57 (46.30) | 41.77 (32.67) |
| 200 | 55.80 (46.42) | 55.80 (46.42) | 55.74 (46.39) | 44.87 (42.15) |
| 500 | 55.69 (46.37) | 55.69 (46.37) | 55.74 (46.39) | 42.01 (31.05) |
| raw (2352) | 55.60 (46.29) | | | |

### KNN

| d | PCA-EVD | PCA-SVD | Kernel PCA | ICA |
|---|---|---|---|---|
| 5 | 67.14 (64.99) | 67.14 (64.99) | 67.49 (65.32) | 64.98 (63.13) |
| 10 | 68.69 (66.60) | 68.69 (66.60) | 68.72 (66.67) | 61.62 (59.68) |
| 20 | 73.05 (71.04) | 73.05 (71.04) | 73.17 (71.19) | 66.85 (65.25) |
| 50 | 74.89 (73.35) | 74.89 (73.35) | 75.01 (73.44) | 61.77 (60.69) |
| 100 | 74.95 (73.38) | 74.95 (73.38) | 74.95 (73.45) | 49.28 (45.21) |
| 200 | 74.95 (73.30) | 74.95 (73.30) | 75.18 (73.56) | 27.13 (24.31) |
| 500 | 74.69 (73.27) | 74.69 (73.27) | 74.69 (73.21) | 14.38 (4.74) |
| raw (2352) | 74.63 (73.19) | | | |

### Best setting per method, chosen on validation

| Classifier | Method | Best d (val) | Val acc | Test acc | Test macro F1 |
|---|---|---|---|---|---|
| Indicator regression | PCA-EVD | 500 | 76.17 | 74.42 | 70.10 |
| Indicator regression | PCA-SVD | 500 | 76.17 | 74.42 | 70.10 |
| Indicator regression | Kernel PCA | 500 | 83.64 | 82.17 | 79.41 |
| Indicator regression | ICA | 500 | 76.17 | 74.42 | 70.10 |
| Polynomial regression | PCA-EVD | 50 | 83.29 | 81.73 | 79.09 |
| Polynomial regression | PCA-SVD | 50 | 83.29 | 81.73 | 79.09 |
| Polynomial regression | Kernel PCA | 50 | 83.35 | 81.88 | 79.26 |
| Polynomial regression | ICA | 50 | 83.29 | 81.73 | 79.09 |
| LDA | PCA-EVD | 500 | 81.19 | 80.42 | 78.18 |
| LDA | PCA-SVD | 500 | 81.19 | 80.42 | 78.18 |
| LDA | Kernel PCA | 500 | 84.64 | 83.92 | 81.93 |
| LDA | ICA | 500 | 81.19 | 80.42 | 78.18 |
| QDA | PCA-EVD | 200 | 84.99 | 84.10 | 80.62 |
| QDA | PCA-SVD | 200 | 84.99 | 84.10 | 80.62 |
| QDA | Kernel PCA | 200 | 85.40 | 84.36 | 81.11 |
| QDA | ICA | 200 | 84.99 | 84.10 | 80.62 |
| K-means | PCA-EVD | 200 | 56.37 | 55.80 | 46.42 |
| K-means | PCA-SVD | 200 | 56.37 | 55.80 | 46.42 |
| K-means | Kernel PCA | 100 | 56.31 | 55.57 | 46.30 |
| K-means | ICA | 5 | 47.20 | 47.24 | 35.57 |
| KNN | PCA-EVD | 100 | 76.05 | 74.95 | 73.38 |
| KNN | PCA-SVD | 100 | 76.05 | 74.95 | 73.38 |
| KNN | Kernel PCA | 100 | 76.46 | 74.95 | 73.45 |
| KNN | ICA | 20 | 68.05 | 66.85 | 65.25 |

## Experiment 3: Computational efficiency

Measured by benchmark.py: every method refitted in a fresh process on the same machine with 8 threads.

| Method | d | Fit time (s) | Extra peak memory (MB) | Transform, test set (s) | Transform per image (ms) |
|---|---|---|---|---|---|
| PCA-EVD | 5 | 8.75 | 430 | 0.0310 | 0.0091 |
| PCA-EVD | 10 | 8.75 | 430 | 0.0363 | 0.0106 |
| PCA-EVD | 20 | 8.75 | 430 | 0.0863 | 0.0252 |
| PCA-EVD | 50 | 8.75 | 430 | 0.0975 | 0.0285 |
| PCA-EVD | 100 | 8.75 | 430 | 0.1231 | 0.0360 |
| PCA-EVD | 200 | 8.75 | 430 | 0.1636 | 0.0478 |
| PCA-EVD | 500 | 8.75 | 430 | 0.3046 | 0.0890 |
| PCA-SVD | 5 | 49.04 | 1099 | 0.0287 | 0.0084 |
| PCA-SVD | 10 | 49.04 | 1099 | 0.0217 | 0.0064 |
| PCA-SVD | 20 | 49.04 | 1099 | 0.0507 | 0.0148 |
| PCA-SVD | 50 | 49.04 | 1099 | 0.1049 | 0.0307 |
| PCA-SVD | 100 | 49.04 | 1099 | 0.1280 | 0.0374 |
| PCA-SVD | 200 | 49.04 | 1099 | 0.1540 | 0.0450 |
| PCA-SVD | 500 | 49.04 | 1099 | 0.2871 | 0.0839 |
| Kernel PCA | 5 | 283.98 | 2806 | 8.0558 | 2.3548 |
| Kernel PCA | 10 | 283.98 | 2806 | 8.0558 | 2.3548 |
| Kernel PCA | 20 | 283.98 | 2806 | 8.0558 | 2.3548 |
| Kernel PCA | 50 | 283.98 | 2806 | 8.0558 | 2.3548 |
| Kernel PCA | 100 | 283.98 | 2806 | 8.0558 | 2.3548 |
| Kernel PCA | 200 | 283.98 | 2806 | 8.0558 | 2.3548 |
| Kernel PCA | 500 | 283.98 | 2806 | 8.0558 | 2.3548 |
| ICA | 5 | 13.49 | 423 | 0.1590 | 0.0465 |
| ICA | 10 | 20.67 | 423 | 0.2244 | 0.0656 |
| ICA | 20 | 14.48 | 436 | 0.2269 | 0.0663 |
| ICA | 50 | 8.70 | 452 | 0.2207 | 0.0645 |
| ICA | 100 | 191.59 | 445 | 0.2028 | 0.0593 |
| ICA | 200 | 125.62 | 436 | 0.3355 | 0.0981 |
| ICA | 500 | 953.55 | 605 | 0.2872 | 0.0840 |

## Notes

- PCA-EVD and PCA-SVD find the same subspace; their results match up to the sign of each component.
- ICA (FastICA) whitens with PCA and then rotates inside that subspace, so its reconstruction equals PCA's.
- Kernel PCA has no exact inverse: its reconstruction uses a kernel ridge decoder trained on 3,000 samples.
- ICA did not converge for d = 5, 10 and 20 (1,000 iterations).
- Scaling: indicator regression and LDA are scale-invariant; QDA and polynomial regression standardise features; KNN and K-means use native feature scales. ICA components have unit variance, so in distance-based classifiers every ICA component counts equally.
- Polynomial regression is degree 2 with ridge (alpha = 1), run up to d = 100. QDA uses reg_param = 1e-3. KNN uses k = 5. K-means uses 8 clusters, each labelled with its majority training class.
- Single runs, no hyperparameter tuning: small differences (under 1 point) may not be meaningful.
