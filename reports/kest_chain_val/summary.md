# Label-free K estimators on frozen dinov3_large (maskcon_new, K-hat on train, ACC own on val)

Provenance: git `9e568262e499ca676578ee3bbc2f160ef19ea32c-dirty`, config `configs/kest_chain_maskcon_new.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Conflicting images excluded from every split:** {'train': 98, 'val': 12, 'test': 101} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout. Fine labels are used for scoring only.

Estimators: {"current_silhouette_pca50": {}, "chain": {"criterion": "chain", "pcs": null, "k_max": 150, "t": 8}, "chain_half": {"criterion": "chain", "pcs": null, "k_max": 150, "t": 4}, "chain_double": {"criterion": "chain", "pcs": null, "k_max": 150, "t": 16}}

| estimator                | K err         | under         | bias           | ACC own (val)   |
|:-------------------------|:--------------|:--------------|:---------------|:----------------|
| current_silhouette_pca50 | 5.500 ± 0.331 | 0.500 ± 0.000 | 0.667 ± 1.188  | 0.748 ± 0.034   |
| chain                    | 2.333 ± 0.072 | 0.083 ± 0.072 | 2.167 ± 0.191  | 0.812 ± 0.014   |
| chain_half               | 7.875 ± 0.250 | 0.000 ± 0.000 | 7.875 ± 0.250  | 0.773 ± 0.003   |
| chain_double             | 2.042 ± 0.144 | 0.625 ± 0.000 | -1.542 ± 0.144 | 0.803 ± 0.007   |

## Per class (mean over seeds): K-hat and ACC own

|                     |   ('k', 'current_silhouette_pca50') |   ('k', 'chain') |   ('k', 'chain_half') |   ('k', 'chain_double') |   ('acc_own', 'current_silhouette_pca50') |   ('acc_own', 'chain') |   ('acc_own', 'chain_half') |   ('acc_own', 'chain_double') |
|:--------------------|------------------------------------:|-----------------:|----------------------:|------------------------:|------------------------------------------:|-----------------------:|----------------------------:|------------------------------:|
| ('Cab', 18)         |                               6.667 |           17.667 |                21.333 |                  14     |                                     0.364 |                  0.711 |                       0.724 |                         0.711 |
| ('Sedan', 50)       |                              47.333 |           55.333 |                69     |                  45.333 |                                     0.741 |                  0.776 |                       0.78  |                         0.735 |
| ('SUV', 36)         |                              36.333 |           39.667 |                46.667 |                  37     |                                     0.872 |                  0.87  |                       0.843 |                         0.837 |
| ('Convertible', 30) |                              34     |           34     |                37.333 |                  31     |                                     0.764 |                  0.767 |                       0.751 |                         0.786 |
| ('Coupe', 29)       |                              39     |           31     |                39.667 |                  27.333 |                                     0.764 |                  0.792 |                       0.789 |                         0.792 |
| ('Hatchback', 14)   |                              22     |           17     |                21     |                  14     |                                     0.901 |                  0.947 |                       0.906 |                         0.971 |
| ('Wagon', 6)        |                               5     |            6     |                 9     |                   5     |                                     0.875 |                  0.875 |                       0.667 |                         0.875 |
| ('Van', 13)         |                              11     |           12.667 |                15     |                  10     |                                     0.704 |                  0.761 |                       0.723 |                         0.717 |
