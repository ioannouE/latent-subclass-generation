# Label-free K estimators on frozen dinov3_large (maskcon_new, K-hat on train, ACC own on val)

Provenance: git `61545afb57817747c9fc9de3843b5ef252c2fa50-dirty`, config `configs/kest_pool_tail_maskcon_new.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Imbalance control:** each coarse class keeps a random share in [0.3, 1.0] of its train images. **Conflicting images excluded from every split:** {'train': 98, 'val': 12, 'test': 101} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout (own_clusters: the estimator's own clusters instead of k-means). Fine labels are used for scoring only.

Estimators: {"sil_pca50": {}, "sil_pool": {"criterion": "pooled"}, "sil_pool_tol": {"criterion": "pooled", "tol": 0.1}, "chain": {"criterion": "chain", "pcs": null, "k_max": 150, "t": 8}}

| estimator    | K err         | under         | bias           | ACC own (val)   |
|:-------------|:--------------|:--------------|:---------------|:----------------|
| sil_pca50    | 6.125 ± 0.901 | 0.417 ± 0.072 | 1.292 ± 0.946  | 0.725 ± 0.031   |
| sil_pool     | 5.708 ± 1.063 | 0.500 ± 0.000 | 0.292 ± 3.103  | 0.753 ± 0.020   |
| sil_pool_tol | 4.042 ± 1.774 | 0.542 ± 0.072 | 0.792 ± 1.258  | 0.781 ± 0.010   |
| chain        | 5.542 ± 1.612 | 0.792 ± 0.072 | -5.375 ± 1.566 | 0.722 ± 0.043   |

## Per class (mean over seeds): K-hat and ACC own

|                     |   ('k', 'sil_pca50') |   ('k', 'sil_pool') |   ('k', 'sil_pool_tol') |   ('k', 'chain') |   ('acc_own', 'sil_pca50') |   ('acc_own', 'sil_pool') |   ('acc_own', 'sil_pool_tol') |   ('acc_own', 'chain') |
|:--------------------|---------------------:|--------------------:|------------------------:|-----------------:|---------------------------:|--------------------------:|------------------------------:|-----------------------:|
| ('Cab', 18)         |                4     |              17.333 |                  18.333 |           11     |                      0.24  |                     0.711 |                         0.698 |                  0.551 |
| ('Sedan', 50)       |               49.333 |              57.333 |                  53.667 |           42.333 |                      0.756 |                     0.758 |                         0.759 |                  0.701 |
| ('SUV', 36)         |               38     |              32     |                  33.333 |           26.667 |                      0.834 |                     0.785 |                         0.814 |                  0.698 |
| ('Convertible', 30) |               38.667 |              28.333 |                  30     |           25.333 |                      0.753 |                     0.71  |                         0.756 |                  0.737 |
| ('Coupe', 29)       |               39     |              26.667 |                  31.667 |           19.333 |                      0.778 |                     0.644 |                         0.732 |                  0.607 |
| ('Hatchback', 14)   |               21     |              16.667 |                  17.667 |           13.333 |                      0.918 |                     0.848 |                         0.906 |                  0.947 |
| ('Wagon', 6)        |                5.667 |               6     |                   6     |            5     |                      0.833 |                     0.861 |                         0.861 |                  0.819 |
| ('Van', 13)         |               10.667 |              14     |                  11.667 |           10     |                      0.686 |                     0.711 |                         0.717 |                  0.717 |
