# Phase 3A · validation ablations

Each row averages coarse classes equally, then seeds 0–2. Percentage columns use 0–100. All methods share Ward counts estimated from training data. The first three rows use the cached iteration 2 pilot. All KSub branches use the pooled a2f encoder. See [protocol](../README.md).

Across 18 repeated runs the minimum assignment agreement was 1.000000. Maximum absolute per-image AP difference was 0.

Differences below use percentage points. Intervals resample coarse classes after seed averaging (10,000 paired draws, 95%, no multiple-comparison adjustment). They do not measure training-seed uncertainty.

## maskcon_new

| method         |   ACC % |   mAP % |   Coverage % |   Coarse % |   R@1 % |   D0/D1 |   D1/D2 |   Var |   Rank |
|:---------------|--------:|--------:|-------------:|-----------:|--------:|--------:|--------:|------:|-------:|
| dino           |  81.386 |  80.009 |       86.216 |     95.379 |  84.588 |   0.409 |   0.880 | 0.421 |  2.496 |
| pooled         |  83.621 |  82.411 |       90.095 |     96.431 |  84.652 |   0.449 |   0.934 | 0.459 |  2.614 |
| pooled_concat  |  83.628 |  84.042 |       88.682 |     96.277 |  86.053 |   0.431 |   0.908 | 0.442 |  2.576 |
| dino_coarse    |  81.918 |  79.847 |       86.526 |     95.791 |  84.152 |   0.410 |   0.758 | 0.422 |  2.490 |
| dino_joint     |  82.394 |  81.895 |       86.798 |     95.937 |  85.026 |   0.366 |   0.793 | 0.378 |  2.448 |
| ksub_joint     |  83.623 |  83.313 |       90.345 |     96.461 |  85.155 |   0.394 |   0.812 | 0.405 |  2.548 |
| concat_coarse  |  84.409 |  83.868 |       89.016 |     96.621 |  85.876 |   0.435 |   0.762 | 0.447 |  2.571 |
| tree_only      |  83.738 |  84.487 |       88.524 |     96.515 |  86.319 |   0.389 |   0.794 | 0.401 |  2.518 |
| prototype_only |  85.188 |  85.199 |       90.146 |     96.689 |  86.155 |   0.378 |   0.803 | 0.389 |  2.518 |
| random_width   |  83.554 |  83.901 |       88.279 |     96.514 |  85.764 |   0.446 |   0.790 | 0.458 |  2.592 |
| pooled_joint   |  84.878 |  84.988 |       90.186 |     96.549 |  86.200 |   0.383 |   0.799 | 0.395 |  2.518 |
| conditional    |  85.110 |  84.917 |       90.331 |     96.549 |  86.235 |   0.396 |   0.825 | 0.408 |  2.530 |
| shuffled       |  84.335 |  83.578 |       88.436 |     97.002 |  85.796 |   0.445 |   0.695 | 0.457 |  2.558 |

### Method minus reference

| method         | reference      | acc                  | ap                   |
|:---------------|:---------------|:---------------------|:---------------------|
| concat_coarse  | pooled_concat  | +0.78 [-0.64, +2.11] | -0.17 [-0.26, -0.08] |
| conditional    | pooled_joint   | +0.23 [-0.54, +0.98] | -0.07 [-0.11, -0.04] |
| dino_coarse    | dino           | +0.53 [-0.61, +1.67] | -0.16 [-0.31, -0.03] |
| dino_joint     | dino_coarse    | +0.48 [-1.17, +2.18] | +2.05 [+1.61, +2.43] |
| pooled_joint   | concat_coarse  | +0.47 [-0.07, +1.01] | +1.12 [+0.80, +1.55] |
| pooled_joint   | dino_joint     | +2.48 [+0.73, +4.43] | +3.09 [+1.92, +4.17] |
| pooled_joint   | ksub_joint     | +1.25 [-0.57, +3.61] | +1.67 [+0.61, +3.49] |
| pooled_joint   | pooled_concat  | +1.25 [-0.18, +2.71] | +0.95 [+0.64, +1.33] |
| pooled_joint   | prototype_only | -0.31 [-0.59, +0.00] | -0.21 [-0.42, -0.01] |
| pooled_joint   | random_width   | +1.32 [+0.74, +1.99] | +1.09 [+0.77, +1.52] |
| pooled_joint   | shuffled       | +0.54 [-0.60, +1.56] | +1.41 [+1.06, +1.93] |
| pooled_joint   | tree_only      | +1.14 [-0.09, +2.66] | +0.50 [+0.24, +0.79] |
| prototype_only | concat_coarse  | +0.78 [+0.38, +1.16] | +1.33 [+1.01, +1.69] |
| tree_only      | concat_coarse  | -0.67 [-1.99, +0.48] | +0.62 [+0.14, +1.24] |

## cifar100

| method         |   ACC % |   mAP % |   Coverage % |   Coarse % |   R@1 % |   D0/D1 |   D1/D2 |   Var |   Rank |
|:---------------|--------:|--------:|-------------:|-----------:|--------:|--------:|--------:|------:|-------:|
| dino           |  90.696 |  76.529 |       96.000 |     96.417 |  92.044 |   0.734 |   0.921 | 0.773 | 21.793 |
| pooled         |  91.541 |  85.204 |       97.667 |     96.281 |  92.851 |   0.687 |   1.016 | 0.732 | 24.155 |
| pooled_concat  |  91.862 |  86.196 |       97.667 |     96.743 |  93.579 |   0.708 |   0.970 | 0.751 | 24.706 |
| dino_coarse    |  89.008 |  75.304 |       95.667 |     96.657 |  91.943 |   0.738 |   0.774 | 0.778 | 21.463 |
| dino_joint     |  91.217 |  83.464 |       97.000 |     96.783 |  92.912 |   0.631 |   0.792 | 0.679 | 20.238 |
| ksub_joint     |  91.541 |  85.841 |       97.667 |     96.395 |  92.765 |   0.600 |   0.908 | 0.650 | 22.084 |
| concat_coarse  |  91.795 |  85.439 |       97.667 |     97.137 |  93.493 |   0.714 |   0.813 | 0.756 | 24.434 |
| tree_only      |  92.539 |  87.533 |       98.000 |     97.164 |  93.719 |   0.621 |   0.821 | 0.670 | 22.732 |
| prototype_only |  91.715 |  87.622 |       97.667 |     97.023 |  93.733 |   0.599 |   0.841 | 0.649 | 22.512 |
| random_width   |  91.682 |  85.516 |       97.333 |     97.090 |  93.526 |   0.722 |   0.841 | 0.764 | 25.208 |
| pooled_joint   |  91.902 |  87.900 |       97.667 |     97.097 |  93.833 |   0.610 |   0.831 | 0.659 | 22.653 |
| conditional    |  91.949 |  88.345 |       97.667 |     97.030 |  94.014 |   0.596 |   0.891 | 0.647 | 22.836 |
| shuffled       |  91.728 |  83.861 |       97.667 |     97.104 |  93.166 |   0.721 |   0.677 | 0.763 | 23.649 |

### Method minus reference

| method         | reference      | acc                  | ap                   |
|:---------------|:---------------|:---------------------|:---------------------|
| concat_coarse  | pooled_concat  | -0.07 [-0.15, +0.02] | -0.76 [-0.91, -0.61] |
| conditional    | pooled_joint   | +0.05 [-0.03, +0.13] | +0.44 [+0.34, +0.55] |
| dino_coarse    | dino           | -1.69 [-4.10, -0.01] | -1.22 [-1.39, -1.07] |
| dino_joint     | dino_coarse    | +2.21 [+0.55, +4.54] | +8.16 [+6.85, +9.53] |
| pooled_joint   | concat_coarse  | +0.11 [-0.01, +0.21] | +2.46 [+2.10, +2.82] |
| pooled_joint   | dino_joint     | +0.69 [-0.78, +2.36] | +4.44 [+3.22, +5.62] |
| pooled_joint   | ksub_joint     | +0.36 [+0.18, +0.54] | +2.06 [+1.65, +2.47] |
| pooled_joint   | pooled_concat  | +0.04 [-0.05, +0.15] | +1.70 [+1.43, +1.99] |
| pooled_joint   | prototype_only | +0.19 [+0.07, +0.30] | +0.28 [+0.11, +0.46] |
| pooled_joint   | random_width   | +0.22 [+0.09, +0.37] | +2.38 [+2.04, +2.73] |
| pooled_joint   | shuffled       | +0.17 [+0.03, +0.31] | +4.04 [+3.48, +4.59] |
| pooled_joint   | tree_only      | -0.64 [-1.32, -0.09] | +0.37 [+0.02, +0.70] |
| prototype_only | concat_coarse  | -0.08 [-0.15, -0.02] | +2.18 [+1.78, +2.58] |
| tree_only      | concat_coarse  | +0.74 [+0.18, +1.46] | +2.09 [+1.70, +2.49] |
