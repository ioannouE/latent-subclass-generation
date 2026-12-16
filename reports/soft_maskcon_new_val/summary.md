# Soft mixture vs k-means on frozen dinov3_large (maskcon_new, fitted on train, scored on val)

**Uses K** (the true K_c). `*_true` arms start from the true train subclass means: diagnostic, not methods.
Provenance: git `73fa6083c922f74083e27863c732e4f4a6dd79a2-dirty`, config `configs/soft_maskcon_new.yaml`, seeds [0, 1, 2], top 50 PCs per class. **Conflicting images excluded from every split:** {'train': 98, 'val': 12, 'test': 101} (conflicting images (same photo under different fine labels) are left out of every split).

Macro means over coarse classes, averaged over seeds (ACC own: ± std over seeds). The three `wrong` columns are shares of all val images and add up to 1 - ACC own. objective: k-means inertia (lower is better; `kmeans` is on f, not comparable) or mixture log-likelihood per image (higher is better; compare `movmf*` without background only). entropy / log K: 0 = hard, 1 = uniform; without the background.

| arm           | ACC own       |   wrong: no cluster |   wrong: surplus cluster |   wrong: other's cluster |   clusters in use / K |   objective (train) |   entropy / log K |   kappa |   background share |
|:--------------|:--------------|--------------------:|-------------------------:|-------------------------:|----------------------:|--------------------:|------------------:|--------:|-------------------:|
| kmeans        | 0.818 ± 0.002 |               0.079 |                    0.04  |                    0.063 |                     1 |             278.237 |           nan     | nan     |            nan     |
| kmeans_pca    | 0.823 ± 0.005 |               0.079 |                    0.037 |                    0.061 |                     1 |             227.205 |           nan     | nan     |            nan     |
| movmf         | 0.823 ± 0.003 |               0.08  |                    0.037 |                    0.06  |                     1 |              54.694 |             0     | 157.19  |              0     |
| movmf_bg      | 0.825 ± 0.005 |               0.079 |                    0.036 |                    0.06  |                     1 |              56.734 |             0.001 | 227.624 |              0.136 |
| movmf_anneal  | 0.696 ± 0.020 |               0.187 |                    0.06  |                    0.057 |                     1 |              49.741 |             0.002 | 121.904 |              0     |
| centroid_true | 0.915 ± 0.000 |               0.015 |                    0.014 |                    0.056 |                     1 |             nan     |           nan     | nan     |            nan     |
| kmeans_true   | 0.870 ± 0.000 |               0.036 |                    0.024 |                    0.07  |                     1 |             234.257 |           nan     | nan     |            nan     |
| movmf_true    | 0.866 ± 0.001 |               0.036 |                    0.037 |                    0.061 |                     1 |              54.265 |             0.001 | 153.83  |              0     |

## Paired difference in ACC own (1000 bootstrap resamples of the val images within coarse class, seeds averaged; 95% CI)

| metric                    |   mean |     lo |     hi |
|:--------------------------|-------:|-------:|-------:|
| movmf - kmeans            |  0.006 | -0.004 |  0.014 |
| movmf_bg - kmeans         |  0.007 | -0.003 |  0.014 |
| movmf_anneal - kmeans     | -0.122 | -0.111 | -0.071 |
| movmf - kmeans_pca        | -0     | -0.002 |  0.002 |
| movmf_bg - kmeans_pca     |  0.002 | -0.006 |  0.007 |
| movmf_anneal - kmeans_pca | -0.128 | -0.117 | -0.077 |

## ACC own per class (mean over seeds)

|                     |   kmeans |   kmeans_pca |   movmf |   movmf_bg |   movmf_anneal |   centroid_true |   kmeans_true |   movmf_true |
|:--------------------|---------:|-------------:|--------:|-----------:|---------------:|----------------:|--------------:|-------------:|
| ('Cab', 18)         |    0.716 |        0.724 |   0.724 |      0.724 |          0.747 |           0.853 |         0.8   |        0.8   |
| ('Sedan', 50)       |    0.766 |        0.779 |   0.779 |      0.777 |          0.641 |           0.938 |         0.863 |        0.857 |
| ('SUV', 36)         |    0.872 |        0.834 |   0.828 |      0.843 |          0.714 |           0.966 |         0.96  |        0.96  |
| ('Convertible', 30) |    0.797 |        0.794 |   0.794 |      0.805 |          0.61  |           0.87  |         0.837 |        0.829 |
| ('Coupe', 29)       |    0.789 |        0.818 |   0.818 |      0.823 |          0.738 |           0.949 |         0.872 |        0.872 |
| ('Hatchback', 14)   |    0.971 |        0.994 |   1     |      0.982 |          0.725 |           1     |         1     |        1     |
| ('Wagon', 6)        |    0.875 |        0.875 |   0.875 |      0.875 |          0.806 |           0.875 |         0.875 |        0.875 |
| ('Van', 13)         |    0.755 |        0.767 |   0.767 |      0.767 |          0.585 |           0.868 |         0.755 |        0.736 |
