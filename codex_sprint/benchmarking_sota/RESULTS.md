# Phase B test results

All 96 benchmark runs plus iteration 2 references. Parent means are averaged across seeds 0–2. The official split loader excludes conflicting images. These are exploratory comparisons on previously inspected test sets.

## Findings

Joint pooled has higher mean retrieval and discovery scores than every external adaptation on each dataset. For BuCSFR with shared Ward counts, the paired retrieval intervals exclude zero on all four datasets. The accuracy interval includes zero on CIFAR-100. The largest differences are on Living-17.

Concatenating the inputs already captures much of the accuracy gain. The additional retrieval gain over concatenation is consistent across datasets. Neither Joint training recipe wins on every dataset.

These are [frozen-feature adaptations](README.md). BuCSFR uses a teacher prototype readout for its own assignments and a student embedding for the shared readout. Their difference combines representation, counts and assignment. FALCON uses the sum of training-estimated counts. Discovery-only methods leave retrieval blank. Do not interpret the results as an end-to-end reproduction or a general SOTA claim.

## Within-parent training-gallery mAP (%)

Mean ± sample SD across seeds.

| Method | Cars | CIFAR-100 | Living-17 | Entity-30 |
|---|---:|---:|---:|---:|
| Joint pooled | 85.20 ± 0.18 | 87.77 ± 0.41 | 84.07 ± 0.30 | 87.55 ± 0.12 |
| Joint Ward | 84.82 ± 0.30 | 87.38 ± 0.35 | 84.21 ± 0.30 | 87.73 ± 0.13 |
| DINO + pooled KSub | 84.20 ± 0.29 | 86.07 ± 0.42 | 82.73 ± 0.29 | 86.99 ± 0.12 |
| DINOv3-L | 79.63 ± 0.00 | 76.64 ± 0.00 | 78.43 ± 0.00 | 80.80 ± 0.00 |
| BuCSFR (Ward) | 82.34 ± 0.29 | 84.69 ± 0.31 | 68.14 ± 0.14 | 83.27 ± 0.28 |
| FALCON (Ward) | 79.99 ± 0.49 | 79.65 ± 0.53 | 80.95 ± 0.96 | 79.99 ± 0.42 |
| MaskCon | 80.40 ± 0.32 | 74.49 ± 1.16 | 80.68 ± 0.66 | 41.71 ± 3.15 |
| Grafit | 71.83 ± 0.24 | 58.02 ± 0.29 | 56.98 ± 1.94 | 47.93 ± 1.82 |

## Hungarian accuracy (%)

Mean ± sample SD across seeds.

| Method | Cars | CIFAR-100 | Living-17 | Entity-30 |
|---|---:|---:|---:|---:|
| Joint pooled | 83.29 ± 0.57 | 91.31 ± 0.66 | 88.27 ± 0.82 | 89.46 ± 0.32 |
| Joint Ward | 83.16 ± 0.31 | 90.69 ± 0.56 | 88.60 ± 0.96 | 89.95 ± 0.37 |
| DINO + pooled KSub | 81.99 ± 0.20 | 91.24 ± 0.69 | 88.20 ± 0.83 | 89.41 ± 0.33 |
| DINOv3-L | 78.95 ± 0.53 | 90.19 ± 0.02 | 86.19 ± 0.12 | 88.89 ± 0.29 |
| BuCSFR (Ward) | 80.91 ± 1.04 | 89.94 ± 0.94 | 70.25 ± 0.31 | 87.01 ± 0.67 |
| BuCSFR (own) | 70.93 ± 1.17 | 67.73 ± 1.84 | 35.73 ± 0.94 | 64.76 ± 0.29 |
| FALCON (Ward) | 77.38 ± 1.16 | 80.78 ± 0.25 | 83.62 ± 1.34 | 85.00 ± 0.87 |
| FALCON (own) | 58.67 ± 1.73 | 80.56 ± 0.16 | 83.66 ± 1.31 | 82.88 ± 0.80 |
| MaskCon | 77.68 ± 0.55 | 75.77 ± 2.27 | 82.75 ± 0.10 | 47.91 ± 2.50 |
| Grafit | 74.67 ± 1.05 | 62.25 ± 1.39 | 56.44 ± 2.49 | 55.32 ± 1.57 |
| GEORGE | 79.56 ± 1.21 | 76.86 ± 0.20 | 77.27 ± 1.51 | 84.00 ± 0.16 |
| DeepDPM | 47.62 ± 1.79 | 71.04 ± 0.50 | 49.39 ± 1.08 | 43.43 ± 0.45 |
| Leiden | 79.30 ± 0.36 | 67.32 ± 0.11 | 52.94 ± 0.19 | 68.68 ± 0.39 |
| HDBSCAN | 78.52 ± 0.00 | 66.46 ± 0.00 | 67.89 ± 0.00 | 71.54 ± 0.00 |

## Mean absolute count error

Mean ± sample SD across seeds.

| Method | Cars | CIFAR-100 | Living-17 | Entity-30 |
|---|---:|---:|---:|---:|
| Joint pooled | 0.42 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.44 ± 0.04 |
| Joint Ward | 0.42 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.44 ± 0.04 |
| DINO + pooled KSub | 0.42 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.44 ± 0.04 |
| DINOv3-L | 0.42 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.44 ± 0.04 |
| BuCSFR (Ward) | 0.42 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.44 ± 0.04 |
| BuCSFR (own) | 11.67 ± 0.75 | 3.67 ± 0.20 | 13.67 ± 0.44 | 8.22 ± 0.14 |
| FALCON (Ward) | 0.42 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.44 ± 0.04 |
| FALCON (own) | 4.08 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.47 ± 0.07 |
| MaskCon | 0.42 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.44 ± 0.04 |
| Grafit | 0.42 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.44 ± 0.04 |
| GEORGE | 3.62 ± 0.54 | 1.65 ± 0.15 | 2.18 ± 0.85 | 1.79 ± 0.10 |
| DeepDPM | 11.92 ± 0.19 | 2.65 ± 0.18 | 7.92 ± 0.09 | 22.03 ± 0.44 |
| Leiden | 4.38 ± 0.25 | 5.52 ± 0.13 | 10.20 ± 0.22 | 11.01 ± 0.20 |
| HDBSCAN | 3.88 ± 0.00 | 3.20 ± 0.00 | 8.00 ± 0.00 | 16.10 ± 0.00 |

## Subclass coverage (%)

Mean ± sample SD across seeds.

| Method | Cars | CIFAR-100 | Living-17 | Entity-30 |
|---|---:|---:|---:|---:|
| Joint pooled | 87.66 ± 1.00 | 96.33 ± 1.15 | 98.04 ± 0.85 | 97.22 ± 0.48 |
| Joint Ward | 87.43 ± 0.28 | 97.67 ± 0.58 | 97.06 ± 0.00 | 97.92 ± 0.42 |
| DINO + pooled KSub | 84.78 ± 0.74 | 96.67 ± 0.58 | 98.04 ± 0.85 | 97.64 ± 0.48 |
| DINOv3-L | 82.31 ± 1.42 | 96.00 ± 0.00 | 94.12 ± 0.00 | 96.81 ± 0.24 |
| BuCSFR (Ward) | 84.67 ± 1.27 | 97.33 ± 1.15 | 78.43 ± 0.85 | 96.94 ± 0.87 |
| BuCSFR (own) | 83.42 ± 0.58 | 84.33 ± 2.08 | 7.84 ± 0.85 | 81.67 ± 1.10 |
| FALCON (Ward) | 81.16 ± 0.52 | 89.33 ± 0.58 | 91.18 ± 3.89 | 93.19 ± 0.87 |
| FALCON (own) | 59.01 ± 2.71 | 89.00 ± 1.73 | 91.67 ± 4.25 | 89.86 ± 0.48 |
| MaskCon | 82.64 ± 0.56 | 80.67 ± 2.52 | 89.71 ± 0.00 | 48.75 ± 2.73 |
| Grafit | 81.01 ± 1.62 | 70.67 ± 3.06 | 58.82 ± 5.30 | 56.94 ± 2.37 |
| GEORGE | 83.50 ± 2.09 | 81.67 ± 0.58 | 81.37 ± 2.25 | 90.83 ± 1.10 |
| DeepDPM | 46.91 ± 2.23 | 86.67 ± 0.58 | 49.51 ± 6.12 | 30.28 ± 1.68 |
| Leiden | 80.75 ± 0.23 | 79.00 ± 2.00 | 56.37 ± 0.85 | 80.00 ± 0.42 |
| HDBSCAN | 79.82 ± 0.00 | 72.00 ± 0.00 | 67.65 ± 0.00 | 76.67 ± 0.00 |

## Joint pooled minus comparator in mAP

Percentage points with unadjusted 95% paired intervals over parents, 10,000 bootstrap samples after averaging seeds.

| Method | Cars | CIFAR-100 | Living-17 | Entity-30 |
|---|---:|---:|---:|---:|
| Joint Ward | +0.38 [-0.06, +0.87] | +0.39 [-0.04, +0.84] | -0.13 [-0.29, -0.00] | -0.18 [-0.41, +0.05] |
| DINO + pooled KSub | +1.00 [+0.64, +1.44] | +1.70 [+1.45, +1.96] | +1.34 [+1.07, +1.64] | +0.57 [+0.46, +0.68] |
| DINOv3-L | +5.57 [+4.16, +6.90] | +11.13 [+8.97, +13.27] | +5.65 [+3.93, +7.47] | +6.75 [+5.57, +8.06] |
| BuCSFR (Ward) | +2.86 [+1.63, +4.03] | +3.08 [+2.19, +4.18] | +15.93 [+14.28, +17.65] | +4.28 [+3.23, +5.40] |
| FALCON (Ward) | +5.20 [+3.67, +6.87] | +8.12 [+6.11, +10.11] | +3.12 [+0.64, +6.59] | +7.57 [+6.26, +8.88] |
| MaskCon | +4.80 [+2.77, +7.34] | +13.28 [+8.58, +18.40] | +3.40 [+0.17, +7.72] | +45.84 [+41.06, +50.63] |
| Grafit | +13.37 [+11.25, +15.61] | +29.75 [+27.64, +32.16] | +27.10 [+23.74, +30.68] | +39.63 [+35.13, +44.09] |

## Joint pooled minus comparator in accuracy

Percentage points with unadjusted 95% paired intervals over parents, 10,000 bootstrap samples after averaging seeds.

| Method | Cars | CIFAR-100 | Living-17 | Entity-30 |
|---|---:|---:|---:|---:|
| Joint Ward | +0.13 [-0.86, +1.58] | +0.63 [+0.20, +1.09] | -0.33 [-0.83, +0.04] | -0.49 [-0.97, -0.05] |
| DINO + pooled KSub | +1.30 [+0.32, +2.31] | +0.07 [-0.01, +0.15] | +0.07 [+0.01, +0.12] | +0.05 [-0.22, +0.35] |
| DINOv3-L | +4.34 [+3.04, +5.91] | +1.13 [-0.17, +2.48] | +2.08 [-0.41, +5.82] | +0.57 [-0.29, +1.50] |
| BuCSFR (Ward) | +2.38 [+0.99, +4.04] | +1.38 [-0.15, +3.00] | +18.02 [+13.28, +23.16] | +2.45 [+1.12, +4.23] |
| BuCSFR (own) | +12.36 [+6.62, +18.93] | +23.58 [+20.06, +27.48] | +52.54 [+49.07, +55.88] | +24.71 [+22.21, +27.07] |
| FALCON (Ward) | +5.92 [+4.14, +8.03] | +10.54 [+7.53, +13.54] | +4.65 [+1.36, +8.88] | +4.46 [+2.93, +5.95] |
| FALCON (own) | +24.63 [+18.83, +28.88] | +10.76 [+7.74, +13.75] | +4.61 [+1.30, +8.86] | +6.58 [+4.84, +8.32] |
| MaskCon | +5.61 [+3.85, +7.51] | +15.55 [+10.15, +21.27] | +5.52 [+1.13, +10.98] | +41.55 [+36.61, +46.43] |
| Grafit | +8.62 [+6.27, +11.37] | +29.06 [+25.49, +32.97] | +31.83 [+27.48, +36.25] | +34.15 [+28.71, +39.53] |
| GEORGE | +3.74 [+0.48, +7.29] | +14.45 [+9.40, +19.71] | +11.00 [+4.36, +18.79] | +5.47 [+3.37, +7.67] |
| DeepDPM | +35.68 [+30.44, +40.92] | +20.28 [+15.31, +25.33] | +38.88 [+33.63, +44.56] | +46.04 [+43.65, +48.34] |
| Leiden | +3.99 [+1.81, +6.52] | +24.00 [+20.27, +27.73] | +35.33 [+31.09, +39.91] | +20.78 [+17.26, +24.34] |
| HDBSCAN | +4.77 [+2.53, +8.13] | +24.86 [+17.81, +31.96] | +20.38 [+11.82, +29.08] | +17.92 [+11.96, +24.59] |
