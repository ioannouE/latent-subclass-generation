# Label-free K estimators on frozen dinov3_large (breeds_living17, K-hat on train, ACC own on val)

Provenance: git `5a6d79667ad46f778c7b5b7995c9cb116a996271-dirty`, config `configs/kest_sustain_breeds_living17.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Conflicting images excluded from every split:** {'train': 1032, 'val': 106, 'test': 77} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout (own_clusters: the estimator's own clusters instead of k-means). Fine labels are used for scoring only.

Estimators: {"sustain": {"criterion": "sustain", "own_clusters": true}, "sustain_kmeans": {"criterion": "sustain"}, "sustain_attention": {"criterion": "sustain", "attention": true, "own_clusters": true}}

| estimator         | K err          | under         | bias           | ACC own (val)   |
|:------------------|:---------------|:--------------|:---------------|:----------------|
| sustain           | 6.529 ± 0.156  | 0.235 ± 0.000 | 5.902 ± 0.090  | 0.688 ± 0.018   |
| sustain_kmeans    | 6.529 ± 0.156  | 0.235 ± 0.000 | 5.902 ± 0.090  | 0.610 ± 0.033   |
| sustain_attention | 44.333 ± 1.698 | 0.118 ± 0.102 | 43.902 ± 2.073 | 0.265 ± 0.012   |

## Per class (mean over seeds): K-hat and ACC own

|                                                               |   ('k', 'sustain') |   ('k', 'sustain_kmeans') |   ('k', 'sustain_attention') |   ('acc_own', 'sustain') |   ('acc_own', 'sustain_kmeans') |   ('acc_own', 'sustain_attention') |
|:--------------------------------------------------------------|-------------------:|--------------------------:|-----------------------------:|-------------------------:|--------------------------------:|-----------------------------------:|
| ('salamander', 4)                                             |              7.667 |                     7.667 |                       42     |                    0.784 |                           0.665 |                              0.323 |
| ('turtle', 4)                                                 |              2.333 |                     2.333 |                       40.667 |                    0.568 |                           0.567 |                              0.292 |
| ('lizard', 4)                                                 |              7.667 |                     7.667 |                       60     |                    0.867 |                           0.708 |                              0.207 |
| ('snake, serpent, ophidian', 4)                               |             12     |                    12     |                       40.667 |                    0.634 |                           0.535 |                              0.286 |
| ('spider', 4)                                                 |              3.667 |                     3.667 |                       41.333 |                    0.641 |                           0.71  |                              0.318 |
| ('grouse', 4)                                                 |              7.333 |                     7.333 |                       60     |                    0.765 |                           0.681 |                              0.21  |
| ('parrot', 4)                                                 |              6.667 |                     6.667 |                       42.667 |                    0.887 |                           0.803 |                              0.422 |
| ('crab', 4)                                                   |              7.333 |                     7.333 |                       60     |                    0.739 |                           0.624 |                              0.165 |
| ('dog, domestic dog, Canis familiaris', 4)                    |              5.333 |                     5.333 |                       60     |                    0.741 |                           0.682 |                              0.176 |
| ('wolf', 4)                                                   |              3     |                     3     |                       21.667 |                    0.615 |                           0.688 |                              0.367 |
| ('fox', 4)                                                    |              4     |                     4     |                       40.667 |                    0.669 |                           0.683 |                              0.246 |
| ('domestic cat, house cat, Felis domesticus, Felis catus', 4) |              7.667 |                     7.667 |                       60     |                    0.694 |                           0.602 |                              0.178 |
| ('bear', 4)                                                   |              6     |                     6     |                       60     |                    0.847 |                           0.687 |                              0.193 |
| ('beetle', 4)                                                 |             13.667 |                    13.667 |                       60     |                    0.649 |                           0.477 |                              0.157 |
| ('butterfly', 4)                                              |             46     |                    46     |                       60     |                    0.349 |                           0.202 |                              0.213 |
| ('ape', 4)                                                    |              6     |                     6     |                        4.667 |                    0.915 |                           0.757 |                              0.567 |
| ('monkey', 4)                                                 |             22     |                    22     |                       60     |                    0.335 |                           0.299 |                              0.189 |
