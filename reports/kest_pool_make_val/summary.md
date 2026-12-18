# Label-free K estimators on frozen dinov3_large (make, K-hat on train, ACC own on val)

Provenance: git `61545afb57817747c9fc9de3843b5ef252c2fa50-dirty`, config `configs/kest_pool_make.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Conflicting images excluded from every split:** {'train': 59, 'val': 8, 'test': 87} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout (own_clusters: the estimator's own clusters instead of k-means). Fine labels are used for scoring only.

Estimators: {"sil_pca50": {}, "sil_pool": {"criterion": "pooled"}, "sil_pool_tol": {"criterion": "pooled", "tol": 0.1}}

| estimator    | K err         | under         | bias          | ACC own (val)   |
|:-------------|:--------------|:--------------|:--------------|:----------------|
| sil_pca50    | 2.078 ± 0.195 | 0.378 ± 0.019 | 0.167 ± 0.120 | 0.727 ± 0.003   |
| sil_pool     | 2.744 ± 0.740 | 0.000 ± 0.000 | 2.744 ± 0.740 | 0.752 ± 0.010   |
| sil_pool_tol | 2.389 ± 0.414 | 0.211 ± 0.019 | 1.167 ± 0.433 | 0.733 ± 0.011   |

## Per class (mean over seeds): K-hat and ACC own

|                      |   ('k', 'sil_pca50') |   ('k', 'sil_pool') |   ('k', 'sil_pool_tol') |   ('acc_own', 'sil_pca50') |   ('acc_own', 'sil_pool') |   ('acc_own', 'sil_pool_tol') |
|:---------------------|---------------------:|--------------------:|------------------------:|---------------------------:|--------------------------:|------------------------------:|
| ('Acura', 6)         |                2     |               8.333 |                   8     |                      0.391 |                     0.884 |                         0.899 |
| ('Aston Martin', 4)  |                2     |               5.333 |                   2     |                      0.312 |                     0.417 |                         0.312 |
| ('Audi', 13)         |                2     |              19.667 |                   2     |                      0.232 |                     0.583 |                         0.232 |
| ('BMW', 13)          |               23     |              18.333 |                  18     |                      0.66  |                     0.705 |                         0.705 |
| ('Bentley', 5)       |                3     |               8.333 |                   3     |                      0.538 |                     0.808 |                         0.538 |
| ('Bugatti', 2)       |                2     |               2.667 |                   2     |                      0.6   |                     0.667 |                         0.6   |
| ('Buick', 4)         |                5     |               5.333 |                   5.333 |                      0.792 |                     0.896 |                         0.896 |
| ('Cadillac', 3)      |                3     |               4.333 |                   4.333 |                      1     |                     0.949 |                         0.949 |
| ('Chevrolet', 22)    |               22.667 |              31     |                  29.333 |                      0.67  |                     0.637 |                         0.659 |
| ('Chrysler', 6)      |                6     |               9     |                   8.667 |                      1     |                     0.859 |                         0.872 |
| ('Dodge', 13)        |               12.333 |              21.667 |                  21     |                      0.754 |                     0.727 |                         0.754 |
| ('FIAT', 2)          |                2     |               2     |                   2     |                      0.667 |                     0.667 |                         0.667 |
| ('Ferrari', 4)       |                4.667 |               5.667 |                   5     |                      0.729 |                     0.75  |                         0.75  |
| ('Ford', 11)         |               13.333 |              18.333 |                  18.333 |                      0.962 |                     0.83  |                         0.83  |
| ('GMC', 5)           |                5     |               8.333 |                   7     |                      1     |                     0.778 |                         0.833 |
| ('HUMMER', 2)        |                2     |               3     |                   2     |                      0.875 |                     0.875 |                         0.875 |
| ('Honda', 3)         |                8.667 |               5.333 |                   5.667 |                      0.688 |                     0.688 |                         0.688 |
| ('Hyundai', 11)      |               18.667 |              15.333 |                  15     |                      0.817 |                     0.841 |                         0.841 |
| ('Infiniti', 2)      |                3     |               2.333 |                   2.333 |                      0.833 |                     0.944 |                         0.944 |
| ('Jeep', 5)          |                4     |               7.333 |                   7     |                      0.818 |                     0.818 |                         0.818 |
| ('Lamborghini', 4)   |                3     |               5.333 |                   3     |                      0.765 |                     0.686 |                         0.765 |
| ('Land Rover', 2)    |                2     |               3     |                   2.333 |                      1     |                     0.875 |                         0.958 |
| ('Mercedes-Benz', 6) |                3     |               9     |                   5     |                      0.5   |                     0.714 |                         0.643 |
| ('Nissan', 4)        |                4     |               6.333 |                   5.333 |                      1     |                     0.922 |                         0.941 |
| ('Rolls-Royce', 3)   |                2.667 |               4     |                   2.667 |                      0.467 |                     0.5   |                         0.467 |
| ('Spyker', 2)        |                2.667 |               3     |                   2.667 |                      0.63  |                     0.556 |                         0.63  |
| ('Suzuki', 4)        |                3     |               5.667 |                   5.333 |                      0.765 |                     0.608 |                         0.627 |
| ('Toyota', 4)        |                3     |               5.667 |                   3     |                      0.75  |                     0.938 |                         0.75  |
| ('Volkswagen', 2)    |                3     |               4.333 |                   3.333 |                      0.692 |                     0.538 |                         0.641 |
| ('Volvo', 3)         |                4.333 |               4.333 |                   4.333 |                      0.897 |                     0.897 |                         0.897 |
