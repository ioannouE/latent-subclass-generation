# Label-free K estimators on frozen dinov3_large (maskcon_new, K-hat on train, ACC own on val)

Provenance: git `61545afb57817747c9fc9de3843b5ef252c2fa50-dirty`, config `configs/kest_pool_maskcon_new.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Conflicting images excluded from every split:** {'train': 98, 'val': 12, 'test': 101} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout (own_clusters: the estimator's own clusters instead of k-means). Fine labels are used for scoring only.

Estimators: {"sil_pca50": {}, "sil_pool": {"criterion": "pooled"}, "sil_pool_tol": {"criterion": "pooled", "tol": 0.1}}

| estimator    | K err         | under         | bias           | ACC own (val)   |
|:-------------|:--------------|:--------------|:---------------|:----------------|
| sil_pca50    | 5.500 ± 0.331 | 0.500 ± 0.000 | 0.667 ± 1.188  | 0.748 ± 0.034   |
| sil_pool     | 0.750 ± 0.661 | 0.458 ± 0.382 | -0.667 ± 0.764 | 0.807 ± 0.008   |
| sil_pool_tol | 1.000 ± 0.451 | 0.458 ± 0.315 | -0.417 ± 0.813 | 0.810 ± 0.007   |

## Per class (mean over seeds): K-hat and ACC own

|                     |   ('k', 'sil_pca50') |   ('k', 'sil_pool') |   ('k', 'sil_pool_tol') |   ('acc_own', 'sil_pca50') |   ('acc_own', 'sil_pool') |   ('acc_own', 'sil_pool_tol') |
|:--------------------|---------------------:|--------------------:|------------------------:|---------------------------:|--------------------------:|------------------------------:|
| ('Cab', 18)         |                6.667 |              17.667 |                  19.333 |                      0.364 |                     0.711 |                         0.724 |
| ('Sedan', 50)       |               47.333 |              48.667 |                  48.667 |                      0.741 |                     0.746 |                         0.746 |
| ('SUV', 36)         |               36.333 |              36     |                  36     |                      0.872 |                     0.857 |                         0.857 |
| ('Convertible', 30) |               34     |              28     |                  28     |                      0.764 |                     0.772 |                         0.772 |
| ('Coupe', 29)       |               39     |              28     |                  28     |                      0.764 |                     0.795 |                         0.795 |
| ('Hatchback', 14)   |               22     |              13.667 |                  14.333 |                      0.901 |                     0.953 |                         0.971 |
| ('Wagon', 6)        |                5     |               6     |                   6     |                      0.875 |                     0.875 |                         0.875 |
| ('Van', 13)         |               11     |              12.667 |                  12.333 |                      0.704 |                     0.748 |                         0.736 |
