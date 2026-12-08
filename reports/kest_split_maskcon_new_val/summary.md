# Label-free K estimators on frozen dinov3_large (maskcon_new, K-hat on train, ACC own on val)

Provenance: git `285a58fbd92c926e29e1f9201c3e11798ac3a401-dirty`, config `configs/kest_split_maskcon_new.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Conflicting images excluded from every split:** {'train': 98, 'val': 12, 'test': 101} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout. Fine labels are used for scoring only.

Estimators: {"sil_pca50": {}, "stability": {"criterion": "stability", "n_splits": 10}, "split_ad": {"criterion": "split"}, "split_ad_n500": {"criterion": "split", "n_test": 500}, "split_bic": {"criterion": "split", "test": "bic"}}

| estimator     | K err          | under         | bias            | ACC own (val)   |
|:--------------|:---------------|:--------------|:----------------|:----------------|
| sil_pca50     | 5.500 ± 0.331  | 0.500 ± 0.000 | 0.667 ± 1.188   | 0.748 ± 0.034   |
| stability     | 14.833 ± 1.422 | 0.792 ± 0.072 | -14.417 ± 1.283 | 0.463 ± 0.022   |
| split_ad      | 1.667 ± 0.688  | 0.375 ± 0.125 | -0.500 ± 0.375  | 0.806 ± 0.008   |
| split_ad_n500 | 2.250 ± 0.820  | 0.583 ± 0.072 | -1.333 ± 0.711  | 0.798 ± 0.002   |
| split_bic     | 3.875 ± 0.125  | 0.042 ± 0.072 | 3.708 ± 0.191   | 0.803 ± 0.006   |

## Per class (mean over seeds): K-hat and ACC own

|                     |   ('k', 'sil_pca50') |   ('k', 'stability') |   ('k', 'split_ad') |   ('k', 'split_ad_n500') |   ('k', 'split_bic') |   ('acc_own', 'sil_pca50') |   ('acc_own', 'stability') |   ('acc_own', 'split_ad') |   ('acc_own', 'split_ad_n500') |   ('acc_own', 'split_bic') |
|:--------------------|---------------------:|---------------------:|--------------------:|-------------------------:|---------------------:|---------------------------:|---------------------------:|--------------------------:|-------------------------------:|---------------------------:|
| ('Cab', 18)         |                6.667 |                4     |              13.333 |                   13.333 |               18.333 |                      0.364 |                      0.24  |                     0.64  |                          0.64  |                      0.742 |
| ('Sedan', 50)       |               47.333 |                2     |              47.333 |                   43.667 |               59     |                      0.741 |                      0.049 |                     0.763 |                          0.727 |                      0.776 |
| ('SUV', 36)         |               36.333 |               36.333 |              37     |                   36.333 |               42.667 |                      0.872 |                      0.837 |                     0.877 |                          0.843 |                      0.848 |
| ('Convertible', 30) |               34     |               11     |              30     |                   30     |               34.667 |                      0.764 |                      0.317 |                     0.797 |                          0.794 |                      0.732 |
| ('Coupe', 29)       |               39     |                2.333 |              31     |                   28.667 |               34.667 |                      0.764 |                      0.1   |                     0.781 |                          0.789 |                      0.775 |
| ('Hatchback', 14)   |               22     |               14.667 |              15.333 |                   15.333 |               16.667 |                      0.901 |                      0.977 |                     0.977 |                          0.977 |                      0.953 |
| ('Wagon', 6)        |                5     |                4     |               6     |                    6     |                6.667 |                      0.875 |                      0.708 |                     0.875 |                          0.875 |                      0.847 |
| ('Van', 13)         |               11     |                6.333 |              12     |                   12     |               13     |                      0.704 |                      0.478 |                     0.742 |                          0.742 |                      0.755 |
