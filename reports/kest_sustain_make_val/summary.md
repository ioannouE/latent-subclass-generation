# Label-free K estimators on frozen dinov3_large (make, K-hat on train, ACC own on val)

Provenance: git `5a6d79667ad46f778c7b5b7995c9cb116a996271-dirty`, config `configs/kest_sustain_make.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Conflicting images excluded from every split:** {'train': 59, 'val': 8, 'test': 87} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout (own_clusters: the estimator's own clusters instead of k-means). Fine labels are used for scoring only.

Estimators: {"sustain": {"criterion": "sustain", "own_clusters": true}, "sustain_kmeans": {"criterion": "sustain"}, "sustain_attention": {"criterion": "sustain", "attention": true, "own_clusters": true}}

| estimator         | K err          | under         | bias           | ACC own (val)   |
|:------------------|:---------------|:--------------|:---------------|:----------------|
| sustain           | 11.589 ± 1.867 | 0.200 ± 0.033 | 10.144 ± 2.341 | 0.604 ± 0.026   |
| sustain_kmeans    | 11.589 ± 1.867 | 0.200 ± 0.033 | 10.144 ± 2.341 | 0.605 ± 0.008   |
| sustain_attention | 32.256 ± 6.131 | 0.222 ± 0.069 | 30.589 ± 6.552 | 0.430 ± 0.013   |

## Per class (mean over seeds): K-hat and ACC own

|                      |   ('k', 'sustain') |   ('k', 'sustain_kmeans') |   ('k', 'sustain_attention') |   ('acc_own', 'sustain') |   ('acc_own', 'sustain_kmeans') |   ('acc_own', 'sustain_attention') |
|:---------------------|-------------------:|--------------------------:|-----------------------------:|-------------------------:|--------------------------------:|-----------------------------------:|
| ('Acura', 6)         |             28     |                    28     |                       60     |                    0.797 |                           0.623 |                              0.522 |
| ('Aston Martin', 4)  |              3.333 |                     3.333 |                       60     |                    0.312 |                           0.396 |                              0.292 |
| ('Audi', 13)         |             22     |                    22     |                       41     |                    0.345 |                           0.357 |                              0.423 |
| ('BMW', 13)          |             17.667 |                    17.667 |                        2     |                    0.282 |                           0.295 |                              0.096 |
| ('Bentley', 5)       |              9.333 |                     9.333 |                        3.333 |                    0.397 |                           0.487 |                              0.397 |
| ('Bugatti', 2)       |              3     |                     3     |                       40.667 |                    0.6   |                           0.6   |                              0.467 |
| ('Buick', 4)         |              7     |                     7     |                       29.667 |                    0.792 |                           0.833 |                              0.396 |
| ('Cadillac', 3)      |              9.667 |                     9.667 |                        3     |                    0.641 |                           0.564 |                              0.436 |
| ('Chevrolet', 22)    |             39.667 |                    39.667 |                       60     |                    0.59  |                           0.634 |                              0.568 |
| ('Chrysler', 6)      |             17     |                    17     |                       59.667 |                    0.821 |                           0.718 |                              0.462 |
| ('Dodge', 13)        |             33.333 |                    33.333 |                       59.333 |                    0.694 |                           0.645 |                              0.563 |
| ('FIAT', 2)          |             41.333 |                    41.333 |                       36.333 |                    0.389 |                           0.333 |                              0.389 |
| ('Ferrari', 4)       |             16     |                    16     |                       22     |                    0.5   |                           0.521 |                              0.333 |
| ('Ford', 11)         |             25     |                    25     |                       60     |                    0.811 |                           0.774 |                              0.585 |
| ('GMC', 5)           |             11.333 |                    11.333 |                       21.333 |                    0.819 |                           0.708 |                              0.333 |
| ('HUMMER', 2)        |              6.667 |                     6.667 |                       56.333 |                    0.667 |                           0.792 |                              0.417 |
| ('Honda', 3)         |              8.667 |                     8.667 |                        2.333 |                    0.646 |                           0.688 |                              0.542 |
| ('Hyundai', 11)      |             32     |                    32     |                       60     |                    0.778 |                           0.746 |                              0.619 |
| ('Infiniti', 2)      |              2.333 |                     2.333 |                       21.333 |                    0.833 |                           0.944 |                              0.556 |
| ('Jeep', 5)          |             20.333 |                    20.333 |                        2     |                    0.727 |                           0.682 |                              0.288 |
| ('Lamborghini', 4)   |              2.333 |                     2.333 |                       22     |                    0.294 |                           0.608 |                              0.333 |
| ('Land Rover', 2)    |              7.667 |                     7.667 |                       40.667 |                    0.625 |                           0.583 |                              0.417 |
| ('Mercedes-Benz', 6) |             26.667 |                    26.667 |                       60     |                    0.56  |                           0.512 |                              0.429 |
| ('Nissan', 4)        |             33     |                    33     |                       43.667 |                    0.686 |                           0.667 |                              0.549 |
| ('Rolls-Royce', 3)   |              2.667 |                     2.667 |                        3     |                    0.433 |                           0.433 |                              0.4   |
| ('Spyker', 2)        |              9.333 |                     9.333 |                       41.667 |                    0.481 |                           0.593 |                              0.333 |
| ('Suzuki', 4)        |             18.333 |                    18.333 |                       40.667 |                    0.431 |                           0.451 |                              0.314 |
| ('Toyota', 4)        |             15     |                    15     |                       55.667 |                    0.708 |                           0.521 |                              0.479 |
| ('Volkswagen', 2)    |              2.667 |                     2.667 |                       23.667 |                    0.692 |                           0.692 |                              0.462 |
| ('Volvo', 3)         |              3     |                     3     |                       56.333 |                    0.769 |                           0.744 |                              0.513 |
