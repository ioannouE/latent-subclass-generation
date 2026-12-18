# Label-free K estimators on frozen dinov3_large (cifar100, K-hat on train, ACC own on val)

Provenance: git `61545afb57817747c9fc9de3843b5ef252c2fa50-dirty`, config `configs/kest_pool_tail_cifar100.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Imbalance control:** each coarse class keeps a random share in [0.3, 1.0] of its train images. **Conflicting images excluded from every split:** {'train': 68, 'val': 5, 'test': 17} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout (own_clusters: the estimator's own clusters instead of k-means). Fine labels are used for scoring only.

Estimators: {"sil_pca50": {}, "sil_pool": {"criterion": "pooled"}, "sil_pool_tol": {"criterion": "pooled", "tol": 0.1}, "stability": {"criterion": "stability", "n_splits": 10}}

| estimator    | K err         | under         | bias           | ACC own (val)   |
|:-------------|:--------------|:--------------|:---------------|:----------------|
| sil_pca50    | 2.183 ± 0.379 | 0.200 ± 0.000 | 1.283 ± 0.379  | 0.752 ± 0.011   |
| sil_pool     | 1.600 ± 0.350 | 0.283 ± 0.058 | 0.667 ± 0.525  | 0.754 ± 0.021   |
| sil_pool_tol | 1.567 ± 0.306 | 0.200 ± 0.050 | 0.767 ± 0.252  | 0.785 ± 0.011   |
| stability    | 0.883 ± 0.076 | 0.367 ± 0.076 | -0.750 ± 0.180 | 0.787 ± 0.022   |

## Per class (mean over seeds): K-hat and ACC own

|                                       |   ('k', 'sil_pca50') |   ('k', 'sil_pool') |   ('k', 'sil_pool_tol') |   ('k', 'stability') |   ('acc_own', 'sil_pca50') |   ('acc_own', 'sil_pool') |   ('acc_own', 'sil_pool_tol') |   ('acc_own', 'stability') |
|:--------------------------------------|---------------------:|--------------------:|------------------------:|---------------------:|---------------------------:|--------------------------:|------------------------------:|---------------------------:|
| ('aquatic_mammals', 5)                |                2     |               6.333 |                   2.333 |                2     |                      0.404 |                     0.74  |                         0.463 |                      0.404 |
| ('fish', 5)                           |                6.667 |               4.667 |                   5.333 |                5     |                      0.784 |                     0.772 |                         0.893 |                      0.924 |
| ('flowers', 5)                        |                6     |               5.667 |                   6     |                5     |                      0.873 |                     0.835 |                         0.893 |                      0.959 |
| ('food_containers', 5)                |                4     |               6.667 |                   6.667 |                2.333 |                      0.752 |                     0.777 |                         0.777 |                      0.455 |
| ('fruit_and_vegetables', 5)           |                6     |               4.667 |                   5.333 |                4.667 |                      0.881 |                     0.711 |                         0.843 |                      0.919 |
| ('household_electrical_devices', 5)   |                7     |               6.333 |                   7     |                5     |                      0.783 |                     0.699 |                         0.821 |                      0.924 |
| ('household_furniture', 5)            |               13.667 |               7     |                   9     |                5     |                      0.509 |                     0.748 |                         0.653 |                      0.916 |
| ('insects', 5)                        |                9     |               4     |                   4.667 |                4     |                      0.703 |                     0.745 |                         0.867 |                      0.737 |
| ('large_carnivores', 5)               |                5.333 |               4     |                   5     |                5     |                      0.924 |                     0.679 |                         0.864 |                      0.953 |
| ('large_man-made_outdoor_things', 5)  |                7     |               6.333 |                   6.333 |                5.667 |                      0.816 |                     0.856 |                         0.856 |                      0.895 |
| ('large_natural_outdoor_scenes', 5)   |                5     |               5.333 |                   5.333 |                5     |                      0.892 |                     0.864 |                         0.864 |                      0.892 |
| ('large_omnivores_and_herbivores', 5) |                5     |               7     |                   5     |                5     |                      1     |                     0.847 |                         1     |                      1     |
| ('medium_mammals', 5)                 |                7     |               7.667 |                   7.667 |                4.667 |                      0.768 |                     0.741 |                         0.741 |                      0.784 |
| ('non-insect_invertebrates', 5)       |                6.333 |               4.333 |                   4.667 |                4.333 |                      0.848 |                     0.741 |                         0.805 |                      0.741 |
| ('people', 5)                         |               12.333 |               6     |                  12.333 |                3.667 |                      0.427 |                     0.53  |                         0.427 |                      0.584 |
| ('reptiles', 5)                       |                5     |               5.333 |                   5.333 |                5     |                      0.969 |                     0.941 |                         0.941 |                      0.969 |
| ('small_mammals', 5)                  |                3     |               6     |                   4.333 |                2.667 |                      0.592 |                     0.697 |                         0.723 |                      0.527 |
| ('trees', 5)                          |                2     |               6     |                   2     |                2     |                      0.402 |                     0.641 |                         0.402 |                      0.402 |
| ('vehicles_1', 5)                     |                7.333 |               4.667 |                   5.333 |                4     |                      0.839 |                     0.844 |                         0.975 |                      0.795 |
| ('vehicles_2', 5)                     |                6     |               5.333 |                   5.667 |                5     |                      0.867 |                     0.68  |                         0.9   |                      0.961 |
