# Label-free K estimators on frozen dinov3_large (breeds_entity30, K-hat on train, ACC own on val)

Provenance: git `5a6d79667ad46f778c7b5b7995c9cb116a996271-dirty`, config `configs/kest_sustain_breeds_entity30.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Conflicting images excluded from every split:** {'train': 1064, 'val': 125, 'test': 123} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout (own_clusters: the estimator's own clusters instead of k-means). Fine labels are used for scoring only.

Estimators: {"sustain": {"criterion": "sustain", "own_clusters": true}, "sustain_kmeans": {"criterion": "sustain"}, "sustain_attention": {"criterion": "sustain", "attention": true, "own_clusters": true}}

| estimator         | K err          | under         | bias           | ACC own (val)   |
|:------------------|:---------------|:--------------|:---------------|:----------------|
| sustain           | 5.678 ± 0.482  | 0.078 ± 0.077 | 5.456 ± 0.671  | 0.763 ± 0.007   |
| sustain_kmeans    | 5.678 ± 0.482  | 0.078 ± 0.077 | 5.456 ± 0.671  | 0.722 ± 0.014   |
| sustain_attention | 52.000 ± 0.000 | 0.000 ± 0.000 | 52.000 ± 0.000 | 0.283 ± 0.002   |

## Per class (mean over seeds): K-hat and ACC own

|                                                                 |   ('k', 'sustain') |   ('k', 'sustain_kmeans') |   ('k', 'sustain_attention') |   ('acc_own', 'sustain') |   ('acc_own', 'sustain_kmeans') |   ('acc_own', 'sustain_attention') |
|:----------------------------------------------------------------|-------------------:|--------------------------:|-----------------------------:|-------------------------:|--------------------------------:|-----------------------------------:|
| ('serpentes', 8)                                                |             11     |                    11     |                           60 |                    0.756 |                           0.739 |                              0.294 |
| ('passerine, passeriform bird', 8)                              |             12.667 |                    12.667 |                           60 |                    0.911 |                           0.794 |                              0.342 |
| ('saurian', 8)                                                  |             10     |                    10     |                           60 |                    0.742 |                           0.792 |                              0.272 |
| ('arachnid, arachnoid', 8)                                      |             12.667 |                    12.667 |                           60 |                    0.775 |                           0.725 |                              0.301 |
| ('aquatic bird', 8)                                             |             15.667 |                    15.667 |                           60 |                    0.83  |                           0.714 |                              0.312 |
| ('crustacean', 8)                                               |              8.667 |                     8.667 |                           60 |                    0.706 |                           0.727 |                              0.287 |
| ('carnivore', 8)                                                |             11     |                    11     |                           60 |                    0.901 |                           0.883 |                              0.268 |
| ('insect', 8)                                                   |             12     |                    12     |                           60 |                    0.86  |                           0.809 |                              0.314 |
| ('ungulate, hoofed mammal', 8)                                  |             11.667 |                    11.667 |                           60 |                    0.898 |                           0.847 |                              0.268 |
| ('primate', 8)                                                  |             11.333 |                    11.333 |                           60 |                    0.876 |                           0.773 |                              0.273 |
| ('bony fish', 8)                                                |             14.333 |                    14.333 |                           60 |                    0.808 |                           0.731 |                              0.34  |
| ('barrier', 8)                                                  |             12.667 |                    12.667 |                           60 |                    0.796 |                           0.722 |                              0.288 |
| ('building, edifice', 8)                                        |              9     |                     9     |                           60 |                    0.762 |                           0.812 |                              0.247 |
| ('electronic equipment', 8)                                     |             11.333 |                    11.333 |                           60 |                    0.819 |                           0.774 |                              0.288 |
| ('footwear, legwear', 8)                                        |             19.667 |                    19.667 |                           60 |                    0.623 |                           0.578 |                              0.283 |
| ('garment', 8)                                                  |             10.333 |                    10.333 |                           60 |                    0.774 |                           0.758 |                              0.259 |
| ('headdress, headgear', 8)                                      |             14     |                    14     |                           60 |                    0.793 |                           0.78  |                              0.269 |
| ('home appliance, household appliance', 8)                      |             10.333 |                    10.333 |                           60 |                    0.837 |                           0.826 |                              0.274 |
| ('kitchen utensil', 8)                                          |             16.667 |                    16.667 |                           60 |                    0.692 |                           0.611 |                              0.263 |
| ('measuring instrument, measuring system, measuring device', 8) |             17.333 |                    17.333 |                           60 |                    0.649 |                           0.575 |                              0.239 |
| ('motor vehicle, automotive vehicle', 8)                        |             16.333 |                    16.333 |                           60 |                    0.622 |                           0.592 |                              0.272 |
| ('musical instrument, instrument', 8)                           |             11.667 |                    11.667 |                           60 |                    0.774 |                           0.806 |                              0.272 |
| ('neckwear', 8)                                                 |              9.333 |                     9.333 |                           60 |                    0.834 |                           0.845 |                              0.281 |
| ('sports equipment', 8)                                         |             20.333 |                    20.333 |                           60 |                    0.614 |                           0.557 |                              0.291 |
| ('tableware', 8)                                                |             14     |                    14     |                           60 |                    0.745 |                           0.659 |                              0.251 |
| ('tool', 8)                                                     |             18     |                    18     |                           60 |                    0.702 |                           0.62  |                              0.286 |
| ('vessel, watercraft', 8)                                       |             16.667 |                    16.667 |                           60 |                    0.635 |                           0.597 |                              0.263 |
| ('dish', 8)                                                     |              9.333 |                     9.333 |                           60 |                    0.821 |                           0.804 |                              0.319 |
| ('vegetable, veggie, veg', 8)                                   |             22.333 |                    22.333 |                           60 |                    0.538 |                           0.482 |                              0.312 |
| ('fruit', 8)                                                    |             13.333 |                    13.333 |                           60 |                    0.793 |                           0.716 |                              0.269 |
