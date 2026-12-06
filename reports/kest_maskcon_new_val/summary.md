# Label-free K estimators on frozen dinov3_large (maskcon_new, K-hat on train, ACC own on val)

Provenance: git `be67263f63f1e07c41f00580da26e826aee32598-dirty`, config `configs/kest_maskcon_new.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Conflicting images excluded from every split:** {'train': 98, 'val': 12, 'test': 101} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout. Fine labels are used for scoring only.

Estimators: {"sil_pca50_k25": {"k_max": 25}, "sil_pca50": {}, "sil_full": {"pcs": null}, "sil_up": {"tol": 0.1}, "stability": {"criterion": "stability", "n_splits": 10}, "eigengap": {"criterion": "eigengap"}}

| estimator     | K err          | under         | bias            | ACC own (val)   |
|:--------------|:---------------|:--------------|:----------------|:----------------|
| sil_pca50_k25 | 8.750 ± 0.696  | 0.875 ± 0.000 | -6.750 ± 0.992  | 0.687 ± 0.031   |
| sil_pca50     | 5.500 ± 0.331  | 0.500 ± 0.000 | 0.667 ± 1.188   | 0.748 ± 0.034   |
| sil_full      | 5.333 ± 0.260  | 0.667 ± 0.072 | -3.000 ± 0.451  | 0.731 ± 0.011   |
| sil_up        | 11.667 ± 0.289 | 0.083 ± 0.072 | 11.500 ± 0.250  | 0.734 ± 0.004   |
| stability     | 14.833 ± 1.422 | 0.792 ± 0.072 | -14.417 ± 1.283 | 0.463 ± 0.022   |
| eigengap      | 7.458 ± 1.161  | 0.125 ± 0.000 | 6.708 ± 1.161   | 0.745 ± 0.012   |

## Per class (mean over seeds): K-hat and ACC own

|                     |   ('k', 'sil_pca50_k25') |   ('k', 'sil_pca50') |   ('k', 'sil_full') |   ('k', 'sil_up') |   ('k', 'stability') |   ('k', 'eigengap') |   ('acc_own', 'sil_pca50_k25') |   ('acc_own', 'sil_pca50') |   ('acc_own', 'sil_full') |   ('acc_own', 'sil_up') |   ('acc_own', 'stability') |   ('acc_own', 'eigengap') |
|:--------------------|-------------------------:|---------------------:|--------------------:|------------------:|---------------------:|--------------------:|-------------------------------:|---------------------------:|--------------------------:|------------------------:|---------------------------:|--------------------------:|
| ('Cab', 18)         |                    6.667 |                6.667 |               4     |            19.333 |                4     |              18     |                          0.364 |                      0.364 |                     0.24  |                   0.724 |                      0.24  |                     0.716 |
| ('Sedan', 50)       |                   23.333 |               47.333 |              39.333 |            60     |                2     |              53.333 |                          0.481 |                      0.741 |                     0.725 |                   0.772 |                      0.049 |                     0.756 |
| ('SUV', 36)         |                   25     |               36.333 |              35.667 |            58     |               36.333 |              33     |                          0.7   |                      0.872 |                     0.87  |                   0.805 |                      0.837 |                     0.855 |
| ('Convertible', 30) |                   25     |               34     |              28.667 |            47.667 |               11     |              44.333 |                          0.721 |                      0.764 |                     0.767 |                   0.688 |                      0.317 |                     0.724 |
| ('Coupe', 29)       |                   24     |               39     |              34     |            51     |                2.333 |              44     |                          0.752 |                      0.764 |                     0.772 |                   0.761 |                      0.1   |                     0.778 |
| ('Hatchback', 14)   |                   22     |               22     |              16.667 |            27.667 |               14.667 |              28     |                          0.901 |                      0.901 |                     0.953 |                   0.813 |                      0.977 |                     0.825 |
| ('Wagon', 6)        |                    5     |                5     |               5     |            11.667 |                4     |              11     |                          0.875 |                      0.875 |                     0.875 |                   0.569 |                      0.708 |                     0.597 |
| ('Van', 13)         |                   11     |               11     |               8.667 |            12.667 |                6.333 |              18     |                          0.704 |                      0.704 |                     0.648 |                   0.742 |                      0.478 |                     0.711 |
