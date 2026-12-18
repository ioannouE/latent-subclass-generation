# Label-free K estimators on frozen dinov3_large (breeds_living17, K-hat on train, ACC own on val)

Provenance: git `61545afb57817747c9fc9de3843b5ef252c2fa50-dirty`, config `configs/kest_pool_breeds_living17.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Conflicting images excluded from every split:** {'train': 1032, 'val': 106, 'test': 77} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout (own_clusters: the estimator's own clusters instead of k-means). Fine labels are used for scoring only.

Estimators: {"sil_pca50": {}, "sil_pool": {"criterion": "pooled"}, "sil_pool_tol": {"criterion": "pooled", "tol": 0.1}}

| estimator    | K err         | under         | bias          | ACC own (val)   |
|:-------------|:--------------|:--------------|:--------------|:----------------|
| sil_pca50    | 1.961 ± 0.180 | 0.137 ± 0.034 | 1.569 ± 0.136 | 0.778 ± 0.009   |
| sil_pool     | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.870 ± 0.000   |
| sil_pool_tol | 0.549 ± 0.170 | 0.118 ± 0.000 | 0.196 ± 0.170 | 0.828 ± 0.003   |

## Per class (mean over seeds): K-hat and ACC own

|                                                               |   ('k', 'sil_pca50') |   ('k', 'sil_pool') |   ('k', 'sil_pool_tol') |   ('acc_own', 'sil_pca50') |   ('acc_own', 'sil_pool') |   ('acc_own', 'sil_pool_tol') |
|:--------------------------------------------------------------|---------------------:|--------------------:|------------------------:|---------------------------:|--------------------------:|------------------------------:|
| ('salamander', 4)                                             |                4     |                   4 |                   4     |                      0.907 |                     0.907 |                         0.907 |
| ('turtle', 4)                                                 |                4     |                   4 |                   4     |                      0.863 |                     0.863 |                         0.863 |
| ('lizard', 4)                                                 |                5     |                   4 |                   4     |                      0.886 |                     0.948 |                         0.948 |
| ('snake, serpent, ophidian', 4)                               |                5     |                   4 |                   4     |                      0.819 |                     0.859 |                         0.859 |
| ('spider', 4)                                                 |                4.333 |                   4 |                   4     |                      0.724 |                     0.849 |                         0.849 |
| ('grouse', 4)                                                 |                6.667 |                   4 |                   4     |                      0.708 |                     0.902 |                         0.902 |
| ('parrot', 4)                                                 |                4     |                   4 |                   4     |                      0.985 |                     0.985 |                         0.985 |
| ('crab', 4)                                                   |                4     |                   4 |                   4     |                      0.871 |                     0.871 |                         0.871 |
| ('dog, domestic dog, Canis familiaris', 4)                    |                4     |                   4 |                   4     |                      0.979 |                     0.979 |                         0.979 |
| ('wolf', 4)                                                   |                2     |                   4 |                   2     |                      0.444 |                     0.898 |                         0.444 |
| ('fox', 4)                                                    |                3     |                   4 |                   3     |                      0.687 |                     0.807 |                         0.687 |
| ('domestic cat, house cat, Felis domesticus, Felis catus', 4) |                4.667 |                   4 |                   4.667 |                      0.797 |                     0.785 |                         0.797 |
| ('bear', 4)                                                   |                4     |                   4 |                   4     |                      0.956 |                     0.956 |                         0.956 |
| ('beetle', 4)                                                 |                4     |                   4 |                   4     |                      0.871 |                     0.871 |                         0.871 |
| ('butterfly', 4)                                              |               20.333 |                   4 |                   7.667 |                      0.353 |                     0.619 |                         0.568 |
| ('ape', 4)                                                    |                4     |                   4 |                   4     |                      0.973 |                     0.973 |                         0.973 |
| ('monkey', 4)                                                 |               11.667 |                   4 |                   6     |                      0.401 |                     0.724 |                         0.626 |
