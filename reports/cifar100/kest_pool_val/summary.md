# Label-free K estimators on frozen dinov3_large (cifar100, K-hat on train, ACC own on val)

Provenance: git `61545afb57817747c9fc9de3843b5ef252c2fa50-dirty`, config `configs/kest_pool_cifar100.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Conflicting images excluded from every split:** {'train': 68, 'val': 5, 'test': 17} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout (own_clusters: the estimator's own clusters instead of k-means). Fine labels are used for scoring only.

Estimators: {"sil_pca50": {}, "sil_pool": {"criterion": "pooled"}, "sil_pool_tol": {"criterion": "pooled", "tol": 0.1}}

| estimator    | K err         | under         | bias          | ACC own (val)   |
|:-------------|:--------------|:--------------|:--------------|:----------------|
| sil_pca50    | 3.050 ± 0.100 | 0.200 ± 0.000 | 2.150 ± 0.100 | 0.721 ± 0.007   |
| sil_pool     | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.828 ± 0.003   |
| sil_pool_tol | 1.950 ± 0.132 | 0.100 ± 0.000 | 1.417 ± 0.176 | 0.779 ± 0.003   |

## Per class (mean over seeds): K-hat and ACC own

|                                       |   ('k', 'sil_pca50') |   ('k', 'sil_pool') |   ('k', 'sil_pool_tol') |   ('acc_own', 'sil_pca50') |   ('acc_own', 'sil_pool') |   ('acc_own', 'sil_pool_tol') |
|:--------------------------------------|---------------------:|--------------------:|------------------------:|---------------------------:|--------------------------:|------------------------------:|
| ('aquatic_mammals', 5)                |                2     |                   6 |                   2.667 |                      0.405 |                     0.729 |                         0.521 |
| ('fish', 5)                           |                7     |                   6 |                   6     |                      0.739 |                     0.828 |                         0.828 |
| ('flowers', 5)                        |                6.333 |                   6 |                   6     |                      0.844 |                     0.873 |                         0.873 |
| ('food_containers', 5)                |                4     |                   6 |                   6     |                      0.752 |                     0.808 |                         0.808 |
| ('fruit_and_vegetables', 5)           |                5     |                   6 |                   6     |                      0.976 |                     0.896 |                         0.896 |
| ('household_electrical_devices', 5)   |                7.333 |                   6 |                   6.333 |                      0.793 |                     0.859 |                         0.847 |
| ('household_furniture', 5)            |               14.333 |                   6 |                   9     |                      0.481 |                     0.829 |                         0.697 |
| ('insects', 5)                        |               12.667 |                   6 |                   6     |                      0.576 |                     0.855 |                         0.855 |
| ('large_carnivores', 5)               |                5     |                   6 |                   6     |                      0.952 |                     0.86  |                         0.86  |
| ('large_man-made_outdoor_things', 5)  |                7     |                   6 |                   6     |                      0.819 |                     0.88  |                         0.88  |
| ('large_natural_outdoor_scenes', 5)   |                5     |                   6 |                   6.333 |                      0.888 |                     0.777 |                         0.772 |
| ('large_omnivores_and_herbivores', 5) |                5     |                   6 |                   5     |                      1     |                     0.936 |                         1     |
| ('medium_mammals', 5)                 |                7     |                   6 |                   6     |                      0.767 |                     0.791 |                         0.791 |
| ('non-insect_invertebrates', 5)       |                7     |                   6 |                   6     |                      0.789 |                     0.832 |                         0.832 |
| ('people', 5)                         |               20     |                   6 |                  20     |                      0.288 |                     0.64  |                         0.288 |
| ('reptiles', 5)                       |                5     |                   6 |                   6     |                      0.968 |                     0.884 |                         0.884 |
| ('small_mammals', 5)                  |                3     |                   6 |                   5     |                      0.592 |                     0.837 |                         0.792 |
| ('trees', 5)                          |                2     |                   6 |                   2     |                      0.402 |                     0.687 |                         0.402 |
| ('vehicles_1', 5)                     |               12.333 |                   6 |                   6     |                      0.532 |                     0.892 |                         0.892 |
| ('vehicles_2', 5)                     |                6     |                   6 |                   6     |                      0.864 |                     0.864 |                         0.864 |
