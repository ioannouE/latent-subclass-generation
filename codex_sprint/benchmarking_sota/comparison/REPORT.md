# R1–R5 representation comparison

Test means over coarse classes, then seeds 0–2. A dash means unavailable. Previously inspected test sets make these exploratory comparisons.

Joint pooled and Joint Ward are our representations. Conditional (Ward) is from iteration 2. Conditional (pooled, 3A) uses another encoder and lacks oracle ACC and stability scores.

R1 measures coarse 20-NN accuracy against training images. R2 measures within-parent test Recall@1 and test-only PCA-50 k-means accuracy at true K. Higher is better.

R3 reports ratios of mean squared distances within subclass (0), between sibling subclasses (1) and across parents (2). Lower is better.

R4 gives within-subclass variance fraction and participation ratio. Interpret with R3, feature width and sample size. Neither has a universal optimum.

R5 measures true-K clustering stability by ARI across three initializations and against 20 bootstrap fits. Higher is better. These scores do not measure K selection.

Heads are Phase B adaptations on frozen DINOv3-L. BuCSFR ResNet-50 uses the authors’ training code on project splits with different pretraining and capacity. Only complete three-seed sets appear.

The frozen BuCSFR merge rule, GEORGE clustering, DeepDPM, Leiden and HDBSCAN reuse DINO embeddings and share the DINO row. Their native partitions are evaluated separately.

Phase B uses saved GPU recall and CPU replay for oracle ACC and R5. One of 900 parent-seed recall replays differed by more than 0.001 percentage points (maximum 0.251).

[Frozen merge results](../frozen_cuts/results/REPORT.md) · [Phase B discovery](../R1_R5.md) · [Image protocol](../original_bucsfr/README.md)

## Cars

| Method | R1 20-NN % | R2 R@1 % | R2 ACC† % | R3 0/1 | R3 1/2 | R4 var | R4 rank | R5 init | R5 boot |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint pooled | 97.976 | 93.336 | 83.027 | 0.383 | 0.795 | 0.397 | 9.727 | 0.954 | 0.938 |
| Joint Ward | 98.046 | 93.222 | 82.737 | 0.384 | 0.795 | 0.398 | 9.569 | 0.953 | 0.938 |
| Conditional (Ward) | 97.889 | 93.228 | 82.965 | 0.397 | 0.821 | 0.411 | 9.765 | 0.954 | 0.939 |
| Conditional (pooled, 3A) | 97.828 | 93.324 | — | 0.396 | 0.822 | 0.410 | 9.921 | — | — |
| DINOv3-L | 94.361 | 93.548 | 79.973 | 0.415 | 0.877 | 0.429 | 9.046 | 0.917 | 0.874 |
| KSub pooled | 97.137 | 93.103 | 83.379 | 0.444 | 0.933 | 0.457 | 11.736 | 0.945 | 0.926 |
| Concat pooled | 96.905 | 93.278 | 82.480 | 0.431 | 0.906 | 0.445 | 10.586 | 0.935 | 0.920 |
| BuCSFR (head) | 97.698 | 91.951 | 80.949 | 0.246 | 0.831 | 0.257 | 2.854 | 0.933 | 0.904 |
| FALCON (head) | 98.628 | 91.107 | 77.973 | 0.226 | 0.453 | 0.237 | 4.643 | 0.911 | 0.889 |
| MaskCon (head) | 98.803 | 90.877 | 76.138 | 0.152 | 0.467 | 0.160 | 4.378 | 0.921 | 0.896 |
| Grafit (head) | 98.636 | 89.865 | 69.308 | 0.358 | 0.184 | 0.376 | 4.049 | 0.835 | 0.787 |
| BuCSFR ResNet-50 | 92.447 | 54.045 | 31.130 | 0.811 | 0.497 | 0.817 | 12.327 | 0.490 | 0.431 |

## CIFAR-100

| Method | R1 20-NN % | R2 R@1 % | R2 ACC† % | R3 0/1 | R3 1/2 | R4 var | R4 rank | R5 init | R5 boot |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint pooled | 97.094 | 93.576 | 91.318 | 0.611 | 0.831 | 0.661 | 30.366 | 0.995 | 0.985 |
| Joint Ward | 97.104 | 93.556 | 90.724 | 0.613 | 0.831 | 0.663 | 30.480 | 0.997 | 0.984 |
| Conditional (Ward) | 97.090 | 93.606 | 90.858 | 0.599 | 0.891 | 0.650 | 30.852 | 0.995 | 0.984 |
| Conditional (pooled, 3A) | 97.114 | 93.683 | — | 0.598 | 0.891 | 0.648 | 30.770 | — | — |
| DINOv3-L | 96.363 | 92.325 | 89.157 | 0.733 | 0.921 | 0.773 | 28.858 | 0.963 | 0.891 |
| KSub pooled | 96.479 | 92.951 | 90.940 | 0.690 | 1.016 | 0.735 | 32.768 | 0.997 | 0.985 |
| Concat pooled | 96.797 | 93.426 | 91.237 | 0.709 | 0.970 | 0.752 | 33.668 | 0.994 | 0.975 |
| BuCSFR (head) | 97.124 | 91.433 | 89.948 | 0.351 | 0.869 | 0.400 | 2.736 | 0.980 | 0.952 |
| FALCON (head) | 97.218 | 92.157 | 81.258 | 0.475 | 0.583 | 0.529 | 10.410 | 0.994 | 0.972 |
| MaskCon (head) | 97.194 | 86.767 | 65.545 | 0.415 | 0.238 | 0.456 | 4.465 | 0.968 | 0.939 |
| Grafit (head) | 97.171 | 88.356 | 43.716 | 0.829 | 0.114 | 0.858 | 4.524 | 0.693 | 0.572 |
| BuCSFR ResNet-50 | 90.188 | 79.827 | 73.199 | 0.689 | 0.744 | 0.733 | 14.823 | 0.944 | 0.835 |

## Living-17

| Method | R1 20-NN % | R2 R@1 % | R2 ACC† % | R3 0/1 | R3 1/2 | R4 var | R4 rank | R5 init | R5 boot |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint pooled | 99.213 | 89.974 | 88.681 | 0.573 | 0.758 | 0.640 | 18.471 | 0.999 | 0.990 |
| Joint Ward | 99.152 | 89.922 | 88.776 | 0.572 | 0.758 | 0.639 | 18.584 | 0.998 | 0.991 |
| Conditional (Ward) | 99.142 | 89.954 | 88.865 | 0.547 | 0.846 | 0.615 | 18.178 | 0.998 | 0.993 |
| Conditional (pooled, 3A) | 99.193 | 89.922 | — | 0.548 | 0.845 | 0.616 | 18.053 | — | — |
| DINOv3-L | 99.206 | 89.560 | 87.728 | 0.674 | 0.855 | 0.732 | 19.098 | 0.977 | 0.920 |
| KSub pooled | 98.896 | 88.440 | 87.822 | 0.673 | 0.953 | 0.732 | 19.247 | 0.994 | 0.982 |
| Concat pooled | 99.004 | 89.754 | 88.243 | 0.673 | 0.905 | 0.732 | 20.987 | 0.996 | 0.973 |
| BuCSFR (head) | 99.060 | 87.939 | 75.999 | 0.612 | 0.930 | 0.678 | 3.369 | 0.787 | 0.683 |
| FALCON (head) | 99.193 | 89.234 | 83.858 | 0.339 | 0.691 | 0.404 | 5.598 | 0.998 | 0.988 |
| MaskCon (head) | 99.124 | 86.313 | 78.166 | 0.235 | 0.288 | 0.282 | 3.112 | 0.996 | 0.941 |
| Grafit (head) | 99.144 | 85.724 | 49.049 | 0.791 | 0.050 | 0.834 | 3.419 | 0.803 | 0.586 |
| BuCSFR ResNet-50 | 96.302 | 83.764 | 78.916 | 0.688 | 0.720 | 0.744 | 9.232 | 0.929 | 0.794 |

## Entity-30

| Method | R1 20-NN % | R2 R@1 % | R2 ACC† % | R3 0/1 | R3 1/2 | R4 var | R4 rank | R5 init | R5 boot |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint pooled | 97.102 | 93.161 | 91.352 | 0.557 | 0.842 | 0.589 | 24.620 | 0.997 | 0.985 |
| Joint Ward | 97.099 | 93.212 | 91.471 | 0.557 | 0.841 | 0.589 | 24.604 | 0.996 | 0.983 |
| Conditional (Ward) | 97.046 | 93.237 | 91.616 | 0.562 | 0.879 | 0.594 | 24.710 | 0.995 | 0.983 |
| Conditional (pooled, 3A) | 97.085 | 93.250 | — | 0.563 | 0.879 | 0.594 | 24.725 | — | — |
| DINOv3-L | 96.401 | 92.385 | 88.318 | 0.647 | 0.950 | 0.676 | 19.725 | 0.967 | 0.907 |
| KSub pooled | 96.548 | 91.490 | 90.518 | 0.620 | 0.990 | 0.651 | 31.953 | 0.997 | 0.988 |
| Concat pooled | 96.903 | 93.025 | 90.983 | 0.633 | 0.970 | 0.663 | 27.221 | 0.994 | 0.981 |
| BuCSFR (head) | 97.505 | 92.002 | 89.586 | 0.323 | 0.902 | 0.352 | 2.276 | 0.972 | 0.936 |
| FALCON (head) | 97.446 | 92.573 | 84.679 | 0.490 | 0.460 | 0.522 | 11.210 | 0.974 | 0.947 |
| MaskCon (head) | 97.466 | 69.052 | 35.239 | 0.578 | 0.159 | 0.595 | 5.019 | 0.808 | 0.748 |
| Grafit (head) | 97.541 | 83.689 | 44.929 | 0.779 | 0.110 | 0.798 | 4.646 | 0.634 | 0.537 |
| BuCSFR ResNet-50 | 90.417 | 79.325 | 72.243 | 0.626 | 0.643 | 0.655 | 10.962 | 0.921 | 0.830 |
