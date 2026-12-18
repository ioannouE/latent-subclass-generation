# Label-free K estimators on frozen dinov3_large (maskcon_new, K-hat on train, ACC own on val)

Provenance: git `5a6d79667ad46f778c7b5b7995c9cb116a996271-dirty`, config `configs/kest_sustain_maskcon_new.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Conflicting images excluded from every split:** {'train': 98, 'val': 12, 'test': 101} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout (own_clusters: the estimator's own clusters instead of k-means). Fine labels are used for scoring only.

Estimators: {"sustain": {"criterion": "sustain", "own_clusters": true}, "sustain_kmeans": {"criterion": "sustain"}, "sustain_attention": {"criterion": "sustain", "attention": true, "own_clusters": true}}

| estimator         | K err          | under         | bias           | ACC own (val)   |
|:------------------|:---------------|:--------------|:---------------|:----------------|
| sustain           | 16.667 ± 2.887 | 0.042 ± 0.072 | 15.667 ± 4.041 | 0.703 ± 0.025   |
| sustain_kmeans    | 16.667 ± 2.887 | 0.042 ± 0.072 | 15.667 ± 4.041 | 0.697 ± 0.014   |
| sustain_attention | 33.958 ± 2.670 | 0.042 ± 0.072 | 33.042 ± 4.258 | 0.635 ± 0.042   |

## Per class (mean over seeds): K-hat and ACC own

|                     |   ('k', 'sustain') |   ('k', 'sustain_kmeans') |   ('k', 'sustain_attention') |   ('acc_own', 'sustain') |   ('acc_own', 'sustain_kmeans') |   ('acc_own', 'sustain_attention') |
|:--------------------|-------------------:|--------------------------:|-----------------------------:|-------------------------:|--------------------------------:|-----------------------------------:|
| ('Cab', 18)         |             26.667 |                    26.667 |                       60     |                    0.56  |                           0.551 |                              0.631 |
| ('Sedan', 50)       |             60     |                    60     |                       60     |                    0.724 |                           0.772 |                              0.727 |
| ('SUV', 36)         |             49.333 |                    49.333 |                       60     |                    0.803 |                           0.805 |                              0.756 |
| ('Convertible', 30) |             46.333 |                    46.333 |                       60     |                    0.721 |                           0.724 |                              0.696 |
| ('Coupe', 29)       |             51.667 |                    51.667 |                       60     |                    0.741 |                           0.766 |                              0.744 |
| ('Hatchback', 14)   |             26.667 |                    26.667 |                       60     |                    0.854 |                           0.825 |                              0.667 |
| ('Wagon', 6)        |             36.333 |                    36.333 |                       59.667 |                    0.514 |                           0.472 |                              0.431 |
| ('Van', 13)         |             24.333 |                    24.333 |                       40.667 |                    0.711 |                           0.66  |                              0.428 |
