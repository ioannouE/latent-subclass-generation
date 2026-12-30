# Unknown-K discovery on held-out images

Held-out test means over parents, then seeds 0–2. SD is across seed means. Previously inspected test sets make comparisons exploratory. No true K was supplied to these fits.

ACC uses Hungarian matching within each parent. Coverage counts subclasses with at least half their examples matched. Recall averages subclass recall. ARI and NMI measure partition agreement.

K is the mean number of clusters selected per parent. MAE averages absolute count error before pooling. Exact is the percentage of parent-seed counts correct. Used counts clusters occupied on test.

Ward rows share train-estimated counts. Joint pooled and Joint Ward differ in training. Phase 3A uses pooled KSub. Sprint search is a frozen-feature component, separate from Joint.

Heads are Phase B DINO adaptations. BuCSFR prototypes use teacher assignments. The frozen merge uses a nested threshold cut. Both have initialization priors, and BREEDS inherits CIFAR settings.

BuCSFR ResNet-50 uses image training and the shared Ward readout. Its native hierarchy is not scored here. Only complete verified three-seed sets are included.

FALCON uses the sum of Ward estimates and allocates outputs to parents. GEORGE uses the clustering stage. Graph and density methods transfer labels from training neighbors.

Intervals compare Joint pooled minus each alternative in ACC points using 10,000 paired parent resamples after seed averaging. They are unadjusted and do not capture training-seed uncertainty.

[Paired intervals](unknown_k_paired.csv) · [Per-seed sources](unknown_k_seeds.csv) · [Shared protocol](../README.md)

## Cars · mean true K 24.50 per parent

| Method | K source | ACC % | SD (pp) | Cover % | ARI | NMI | K | K MAE | Exact % | Used | Recall % |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint pooled | Ward | 83.293 | 0.568 | 87.664 | 0.789 | 0.899 | 24.167 | 0.417 | 66.667 | 24.167 | 82.779 |
| Joint Ward | Ward | 83.159 | 0.308 | 87.425 | 0.789 | 0.898 | 24.167 | 0.417 | 66.667 | 24.167 | 82.622 |
| Conditional (Ward) | Ward | 83.085 | 1.030 | 86.995 | 0.788 | 0.897 | 24.167 | 0.417 | 66.667 | 24.167 | 82.522 |
| DINO + KSub | Ward | 81.993 | 0.195 | 84.781 | 0.782 | 0.895 | 24.167 | 0.417 | 66.667 | 24.167 | 81.512 |
| KSub pooled | Ward | 82.416 | 0.900 | 86.904 | 0.768 | 0.883 | 24.167 | 0.417 | 66.667 | 24.167 | 81.941 |
| DINOv3-L | Ward | 78.952 | 0.527 | 82.315 | 0.748 | 0.883 | 24.167 | 0.417 | 66.667 | 24.125 | 77.918 |
| BuCSFR head | Ward | 80.911 | 1.040 | 84.673 | 0.768 | 0.888 | 24.167 | 0.417 | 66.667 | 24.167 | 80.454 |
| FALCON head | Ward | 77.377 | 1.157 | 81.158 | 0.737 | 0.882 | 24.167 | 0.417 | 66.667 | 24.167 | 76.219 |
| MaskCon head | Ward | 77.683 | 0.554 | 82.641 | 0.736 | 0.881 | 24.167 | 0.417 | 66.667 | 24.125 | 76.603 |
| Grafit head | Ward | 74.670 | 1.046 | 81.014 | 0.678 | 0.841 | 24.167 | 0.417 | 66.667 | 24.167 | 73.573 |
| BuCSFR ResNet-50 | Ward | 29.972 | 0.506 | 16.253 | 0.138 | 0.348 | 24.167 | 0.417 | 66.667 | 24.167 | 30.040 |
| Conditional (pooled, 3A) | Ward | 83.396 | 0.248 | 86.741 | 0.793 | 0.899 | 24.167 | 0.417 | 66.667 | 24.167 | 82.910 |
| Tree only (3A) | Ward | 82.084 | 0.647 | 85.279 | 0.785 | 0.897 | 24.167 | 0.417 | 66.667 | 24.167 | 81.547 |
| Prototype only (3A) | Ward | 83.408 | 0.070 | 86.661 | 0.793 | 0.898 | 24.167 | 0.417 | 66.667 | 24.167 | 82.897 |
| BuCSFR prototypes | Teacher | 70.929 | 1.175 | 83.422 | 0.688 | 0.851 | 36.167 | 11.667 | 0.000 | 36.167 | 70.861 |
| FALCON classifier | Ward total | 58.666 | 1.725 | 59.007 | 0.564 | 0.812 | 24.167 | 4.083 | 0.000 | 18.958 | 57.498 |
| GEORGE | Silhouette | 79.557 | 1.213 | 83.499 | 0.759 | 0.898 | 23.458 | 3.625 | 8.333 | 23.458 | 78.101 |
| DeepDPM | DeepDPM | 47.616 | 1.793 | 46.909 | 0.463 | 0.760 | 12.583 | 11.917 | 0.000 | 12.583 | 45.659 |
| Leiden | Leiden | 79.305 | 0.355 | 80.750 | 0.756 | 0.896 | 20.125 | 4.375 | 25.000 | 20.125 | 78.132 |
| HDBSCAN | HDBSCAN | 78.521 | 0.000 | 79.817 | 0.754 | 0.915 | 21.125 | 3.875 | 0.000 | 21.125 | 76.678 |
| BuCSFR merge (DINO) | Threshold | 37.939 | 2.450 | 33.793 | 0.334 | 0.551 | 80.958 | 63.542 | 0.000 | 73.792 | 37.048 |
| KSub init (DINO) | Pooled | 78.802 | 0.712 | 82.005 | 0.748 | 0.882 | 23.833 | 0.750 | 50.000 | 23.750 | 77.738 |
| KSub soft (DINO) | Pooled | 79.162 | 1.518 | 82.431 | 0.752 | 0.884 | 23.833 | 0.750 | 50.000 | 23.833 | 78.022 |
| Sprint search (DINO) | Ward | 82.453 | 0.600 | 86.524 | 0.776 | 0.885 | 24.167 | 0.417 | 66.667 | 24.167 | 82.013 |

## CIFAR-100 · mean true K 5.00 per parent

| Method | K source | ACC % | SD (pp) | Cover % | ARI | NMI | K | K MAE | Exact % | Used | Recall % |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint pooled | Ward | 91.315 | 0.662 | 96.333 | 0.823 | 0.831 | 5.000 | 0.000 | 100.000 | 5.000 | 91.323 |
| Joint Ward | Ward | 90.688 | 0.561 | 97.667 | 0.811 | 0.824 | 5.000 | 0.000 | 100.000 | 5.000 | 90.695 |
| Conditional (Ward) | Ward | 90.785 | 0.583 | 97.000 | 0.814 | 0.825 | 5.000 | 0.000 | 100.000 | 5.000 | 90.792 |
| DINO + KSub | Ward | 91.245 | 0.695 | 96.667 | 0.821 | 0.829 | 5.000 | 0.000 | 100.000 | 5.000 | 91.252 |
| KSub pooled | Ward | 90.930 | 0.757 | 96.333 | 0.815 | 0.822 | 5.000 | 0.000 | 100.000 | 5.000 | 90.939 |
| DINOv3-L | Ward | 90.186 | 0.017 | 96.000 | 0.802 | 0.810 | 5.000 | 0.000 | 100.000 | 5.000 | 90.177 |
| BuCSFR head | Ward | 89.936 | 0.942 | 97.333 | 0.791 | 0.800 | 5.000 | 0.000 | 100.000 | 5.000 | 89.937 |
| FALCON head | Ward | 80.776 | 0.255 | 89.333 | 0.670 | 0.713 | 5.000 | 0.000 | 100.000 | 5.000 | 80.777 |
| MaskCon head | Ward | 75.767 | 2.273 | 80.667 | 0.636 | 0.679 | 5.000 | 0.000 | 100.000 | 5.000 | 75.772 |
| Grafit head | Ward | 62.250 | 1.393 | 70.667 | 0.407 | 0.467 | 5.000 | 0.000 | 100.000 | 5.000 | 62.240 |
| BuCSFR ResNet-50 | Ward | 76.325 | 0.252 | 87.667 | 0.569 | 0.604 | 5.000 | 0.000 | 100.000 | 5.000 | 76.325 |
| Conditional (pooled, 3A) | Ward | 91.422 | 0.645 | 96.667 | 0.825 | 0.832 | 5.000 | 0.000 | 100.000 | 5.000 | 91.430 |
| Tree only (3A) | Ward | 91.991 | 0.528 | 96.667 | 0.835 | 0.839 | 5.000 | 0.000 | 100.000 | 5.000 | 91.997 |
| Prototype only (3A) | Ward | 91.158 | 0.709 | 96.333 | 0.819 | 0.827 | 5.000 | 0.000 | 100.000 | 5.000 | 91.166 |
| BuCSFR prototypes | Teacher | 67.731 | 1.841 | 84.333 | 0.637 | 0.728 | 8.667 | 3.667 | 0.000 | 8.667 | 67.733 |
| FALCON classifier | Ward total | 80.556 | 0.155 | 89.000 | 0.667 | 0.711 | 5.000 | 0.000 | 100.000 | 5.000 | 80.559 |
| GEORGE | Silhouette | 76.863 | 0.205 | 81.667 | 0.697 | 0.774 | 5.383 | 1.650 | 31.667 | 5.383 | 76.836 |
| DeepDPM | DeepDPM | 71.036 | 0.497 | 86.667 | 0.635 | 0.729 | 7.250 | 2.650 | 10.000 | 7.217 | 71.029 |
| Leiden | Leiden | 67.318 | 0.108 | 79.000 | 0.618 | 0.712 | 10.517 | 5.517 | 0.000 | 10.517 | 67.317 |
| HDBSCAN | HDBSCAN | 66.460 | 0.000 | 72.000 | 0.577 | 0.680 | 6.600 | 3.200 | 5.000 | 6.600 | 66.439 |
| BuCSFR merge (DINO) | Threshold | 28.242 | 2.106 | 28.333 | 0.127 | 0.194 | 1.417 | 3.583 | 0.000 | 1.417 | 28.207 |
| KSub init (DINO) | Pooled | 82.588 | 0.341 | 96.000 | 0.742 | 0.773 | 6.000 | 1.000 | 0.000 | 6.000 | 82.583 |
| KSub soft (DINO) | Pooled | 83.627 | 0.194 | 97.333 | 0.761 | 0.778 | 6.000 | 1.000 | 0.000 | 6.000 | 83.620 |
| Sprint search (DINO) | Ward | 90.202 | 0.042 | 96.000 | 0.802 | 0.810 | 5.000 | 0.000 | 100.000 | 5.000 | 90.194 |

## Living-17 · mean true K 4.00 per parent

| Method | K source | ACC % | SD (pp) | Cover % | ARI | NMI | K | K MAE | Exact % | Used | Recall % |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint pooled | Ward | 88.270 | 0.821 | 98.039 | 0.741 | 0.755 | 4.000 | 0.000 | 100.000 | 4.000 | 88.155 |
| Joint Ward | Ward | 88.596 | 0.965 | 97.059 | 0.748 | 0.760 | 4.000 | 0.000 | 100.000 | 4.000 | 88.468 |
| Conditional (Ward) | Ward | 88.716 | 0.924 | 97.059 | 0.751 | 0.762 | 4.000 | 0.000 | 100.000 | 4.000 | 88.589 |
| DINO + KSub | Ward | 88.200 | 0.825 | 98.039 | 0.740 | 0.754 | 4.000 | 0.000 | 100.000 | 4.000 | 88.082 |
| KSub pooled | Ward | 87.639 | 0.793 | 98.529 | 0.727 | 0.743 | 4.000 | 0.000 | 100.000 | 4.000 | 87.514 |
| DINOv3-L | Ward | 86.193 | 0.119 | 94.118 | 0.723 | 0.744 | 4.000 | 0.000 | 100.000 | 4.000 | 86.079 |
| BuCSFR head | Ward | 70.248 | 0.315 | 78.431 | 0.482 | 0.553 | 4.000 | 0.000 | 100.000 | 4.000 | 70.071 |
| FALCON head | Ward | 83.623 | 1.337 | 91.176 | 0.679 | 0.691 | 4.000 | 0.000 | 100.000 | 4.000 | 83.476 |
| MaskCon head | Ward | 82.754 | 0.099 | 89.706 | 0.682 | 0.710 | 4.000 | 0.000 | 100.000 | 4.000 | 82.477 |
| Grafit head | Ward | 56.438 | 2.489 | 58.824 | 0.293 | 0.351 | 4.000 | 0.000 | 100.000 | 4.000 | 56.402 |
| BuCSFR ResNet-50 | Ward | 82.309 | 0.271 | 93.627 | 0.637 | 0.656 | 4.000 | 0.000 | 100.000 | 4.000 | 82.185 |
| Conditional (pooled, 3A) | Ward | 88.458 | 0.759 | 97.549 | 0.746 | 0.759 | 4.000 | 0.000 | 100.000 | 4.000 | 88.341 |
| Tree only (3A) | Ward | 88.737 | 0.545 | 97.059 | 0.750 | 0.763 | 4.000 | 0.000 | 100.000 | 4.000 | 88.603 |
| Prototype only (3A) | Ward | 87.963 | 0.925 | 98.039 | 0.734 | 0.750 | 4.000 | 0.000 | 100.000 | 4.000 | 87.849 |
| BuCSFR prototypes | Teacher | 35.732 | 0.943 | 7.843 | 0.292 | 0.555 | 17.667 | 13.667 | 0.000 | 17.588 | 35.718 |
| FALCON classifier | Ward total | 83.663 | 1.311 | 91.667 | 0.679 | 0.690 | 4.000 | 0.000 | 100.000 | 4.000 | 83.526 |
| GEORGE | Silhouette | 77.274 | 1.510 | 81.373 | 0.650 | 0.692 | 5.667 | 2.176 | 50.980 | 5.529 | 77.064 |
| DeepDPM | DeepDPM | 49.392 | 1.082 | 49.510 | 0.412 | 0.600 | 11.922 | 7.922 | 0.000 | 11.745 | 49.417 |
| Leiden | Leiden | 52.939 | 0.191 | 56.373 | 0.449 | 0.610 | 14.196 | 10.196 | 0.000 | 13.451 | 52.804 |
| HDBSCAN | HDBSCAN | 67.889 | 0.000 | 67.647 | 0.551 | 0.615 | 11.529 | 8.000 | 5.882 | 9.588 | 67.382 |
| BuCSFR merge (DINO) | Threshold | 76.144 | 1.027 | 81.863 | 0.611 | 0.657 | 3.471 | 0.608 | 41.176 | 3.471 | 75.793 |
| KSub init (DINO) | Pooled | 86.193 | 0.119 | 94.118 | 0.723 | 0.744 | 4.000 | 0.000 | 100.000 | 4.000 | 86.079 |
| KSub soft (DINO) | Pooled | 88.374 | 0.034 | 97.059 | 0.748 | 0.752 | 4.000 | 0.000 | 100.000 | 4.000 | 88.263 |
| Sprint search (DINO) | Ward | 88.419 | 0.354 | 96.078 | 0.748 | 0.756 | 4.000 | 0.000 | 100.000 | 4.000 | 88.308 |

## Entity-30 · mean true K 8.00 per parent

| Method | K source | ACC % | SD (pp) | Cover % | ARI | NMI | K | K MAE | Exact % | Used | Recall % |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint pooled | Ward | 89.463 | 0.323 | 97.222 | 0.825 | 0.868 | 8.444 | 0.444 | 55.556 | 8.444 | 89.347 |
| Joint Ward | Ward | 89.952 | 0.366 | 97.917 | 0.829 | 0.870 | 8.444 | 0.444 | 55.556 | 8.444 | 89.844 |
| Conditional (Ward) | Ward | 90.157 | 0.185 | 97.778 | 0.832 | 0.872 | 8.444 | 0.444 | 55.556 | 8.444 | 90.046 |
| DINO + KSub | Ward | 89.410 | 0.330 | 97.639 | 0.823 | 0.867 | 8.444 | 0.444 | 55.556 | 8.444 | 89.290 |
| KSub pooled | Ward | 88.399 | 0.563 | 97.500 | 0.809 | 0.858 | 8.444 | 0.444 | 55.556 | 8.444 | 88.277 |
| DINOv3-L | Ward | 88.894 | 0.291 | 96.806 | 0.821 | 0.867 | 8.444 | 0.444 | 55.556 | 8.444 | 88.730 |
| BuCSFR head | Ward | 87.012 | 0.674 | 96.944 | 0.791 | 0.847 | 8.444 | 0.444 | 55.556 | 8.444 | 86.931 |
| FALCON head | Ward | 85.002 | 0.869 | 93.194 | 0.770 | 0.833 | 8.444 | 0.444 | 55.556 | 8.444 | 84.851 |
| MaskCon head | Ward | 47.911 | 2.498 | 48.750 | 0.317 | 0.438 | 8.444 | 0.444 | 55.556 | 8.444 | 47.686 |
| Grafit head | Ward | 55.316 | 1.573 | 56.944 | 0.354 | 0.470 | 8.444 | 0.444 | 55.556 | 8.444 | 55.207 |
| BuCSFR ResNet-50 | Ward | 75.069 | 0.644 | 90.556 | 0.579 | 0.694 | 8.444 | 0.444 | 55.556 | 8.444 | 74.975 |
| Conditional (pooled, 3A) | Ward | 89.738 | 0.267 | 97.361 | 0.828 | 0.870 | 8.444 | 0.444 | 55.556 | 8.444 | 89.616 |
| Tree only (3A) | Ward | 90.043 | 0.294 | 97.639 | 0.831 | 0.873 | 8.444 | 0.444 | 55.556 | 8.444 | 89.942 |
| Prototype only (3A) | Ward | 89.294 | 0.243 | 97.361 | 0.821 | 0.866 | 8.444 | 0.444 | 55.556 | 8.444 | 89.177 |
| BuCSFR prototypes | Teacher | 64.758 | 0.287 | 81.667 | 0.634 | 0.785 | 16.222 | 8.222 | 0.000 | 16.178 | 64.681 |
| FALCON classifier | Ward total | 82.883 | 0.798 | 89.861 | 0.747 | 0.822 | 8.444 | 0.467 | 53.333 | 8.100 | 82.728 |
| GEORGE | Silhouette | 83.998 | 0.164 | 90.833 | 0.772 | 0.846 | 9.100 | 1.789 | 14.444 | 8.944 | 83.840 |
| DeepDPM | DeepDPM | 43.427 | 0.446 | 30.278 | 0.411 | 0.701 | 30.033 | 22.033 | 0.000 | 29.400 | 43.395 |
| Leiden | Leiden | 68.684 | 0.388 | 80.000 | 0.655 | 0.784 | 19.011 | 11.011 | 0.000 | 18.289 | 68.603 |
| HDBSCAN | HDBSCAN | 71.543 | 0.000 | 76.667 | 0.671 | 0.751 | 23.367 | 16.100 | 0.000 | 20.100 | 71.376 |
| BuCSFR merge (DINO) | Threshold | 79.666 | 0.885 | 85.694 | 0.720 | 0.808 | 7.122 | 1.056 | 25.556 | 7.122 | 79.410 |
| KSub init (DINO) | Pooled | 88.426 | 1.616 | 96.667 | 0.820 | 0.864 | 8.611 | 0.611 | 38.889 | 8.611 | 88.282 |
| KSub soft (DINO) | Pooled | 89.274 | 1.964 | 97.222 | 0.834 | 0.873 | 8.611 | 0.611 | 38.889 | 8.611 | 89.156 |
| Sprint search (DINO) | Ward | 89.237 | 0.471 | 96.806 | 0.828 | 0.870 | 8.444 | 0.444 | 55.556 | 8.444 | 89.073 |
