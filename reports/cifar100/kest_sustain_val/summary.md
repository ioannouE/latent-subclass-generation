# Label-free K estimators on frozen dinov3_large (cifar100, K-hat on train, ACC own on val)

Provenance: git `5a6d79667ad46f778c7b5b7995c9cb116a996271-dirty`, config `configs/kest_sustain_cifar100.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Conflicting images excluded from every split:** {'train': 68, 'val': 5, 'test': 17} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout (own_clusters: the estimator's own clusters instead of k-means). Fine labels are used for scoring only.

Estimators: {"sustain": {"criterion": "sustain", "own_clusters": true}, "sustain_kmeans": {"criterion": "sustain"}, "sustain_attention": {"criterion": "sustain", "attention": true, "own_clusters": true}}

| estimator         | K err          | under         | bias           | ACC own (val)   |
|:------------------|:---------------|:--------------|:---------------|:----------------|
| sustain           | 7.083 ± 0.875  | 0.250 ± 0.000 | 5.950 ± 0.976  | 0.638 ± 0.007   |
| sustain_kmeans    | 7.083 ± 0.875  | 0.250 ± 0.000 | 5.950 ± 0.976  | 0.588 ± 0.013   |
| sustain_attention | 49.700 ± 0.050 | 0.067 ± 0.029 | 49.333 ± 0.076 | 0.260 ± 0.016   |

## Per class (mean over seeds): K-hat and ACC own

|                                       |   ('k', 'sustain') |   ('k', 'sustain_kmeans') |   ('k', 'sustain_attention') |   ('acc_own', 'sustain') |   ('acc_own', 'sustain_kmeans') |   ('acc_own', 'sustain_attention') |
|:--------------------------------------|-------------------:|--------------------------:|-----------------------------:|-------------------------:|--------------------------------:|-----------------------------------:|
| ('aquatic_mammals', 5)                |              4.667 |                     4.667 |                       60     |                    0.489 |                           0.478 |                              0.246 |
| ('fish', 5)                           |              9     |                     9     |                       60     |                    0.783 |                           0.767 |                              0.243 |
| ('flowers', 5)                        |             15.333 |                    15.333 |                       41     |                    0.671 |                           0.605 |                              0.356 |
| ('food_containers', 5)                |              8     |                     8     |                       60     |                    0.784 |                           0.672 |                              0.207 |
| ('fruit_and_vegetables', 5)           |              8.667 |                     8.667 |                       40.667 |                    0.745 |                           0.603 |                              0.316 |
| ('household_electrical_devices', 5)   |             31.667 |                    31.667 |                       60     |                    0.456 |                           0.383 |                              0.272 |
| ('household_furniture', 5)            |             23     |                    23     |                       60     |                    0.432 |                           0.367 |                              0.204 |
| ('insects', 5)                        |             19.333 |                    19.333 |                       60     |                    0.591 |                           0.443 |                              0.2   |
| ('large_carnivores', 5)               |             13     |                    13     |                       60     |                    0.701 |                           0.632 |                              0.233 |
| ('large_man-made_outdoor_things', 5)  |              7     |                     7     |                       60     |                    0.812 |                           0.8   |                              0.204 |
| ('large_natural_outdoor_scenes', 5)   |             12     |                    12     |                       60     |                    0.603 |                           0.516 |                              0.209 |
| ('large_omnivores_and_herbivores', 5) |              3.333 |                     3.333 |                       60     |                    0.665 |                           0.667 |                              0.233 |
| ('medium_mammals', 5)                 |              6.667 |                     6.667 |                       60     |                    0.715 |                           0.72  |                              0.284 |
| ('non-insect_invertebrates', 5)       |              6.333 |                     6.333 |                       60     |                    0.703 |                           0.701 |                              0.244 |
| ('people', 5)                         |             15.667 |                    15.667 |                       60     |                    0.387 |                           0.36  |                              0.194 |
| ('reptiles', 5)                       |              6.333 |                     6.333 |                       41.667 |                    0.873 |                           0.857 |                              0.389 |
| ('small_mammals', 5)                  |              5     |                     5     |                       42     |                    0.707 |                           0.697 |                              0.369 |
| ('trees', 5)                          |              2     |                     2     |                       40.667 |                    0.402 |                           0.402 |                              0.278 |
| ('vehicles_1', 5)                     |             15.667 |                    15.667 |                       60     |                    0.552 |                           0.461 |                              0.223 |
| ('vehicles_2', 5)                     |              6.333 |                     6.333 |                       40.667 |                    0.695 |                           0.633 |                              0.295 |
