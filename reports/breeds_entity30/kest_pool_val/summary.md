# Label-free K estimators on frozen dinov3_large (breeds_entity30, K-hat on train, ACC own on val)

Provenance: git `61545afb57817747c9fc9de3843b5ef252c2fa50-dirty`, config `configs/kest_pool_breeds_entity30.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Conflicting images excluded from every split:** {'train': 1064, 'val': 125, 'test': 123} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout (own_clusters: the estimator's own clusters instead of k-means). Fine labels are used for scoring only.

Estimators: {"sil_pca50": {}, "sil_pool": {"criterion": "pooled"}, "sil_pool_tol": {"criterion": "pooled", "tol": 0.1}}

| estimator    | K err         | under         | bias          | ACC own (val)   |
|:-------------|:--------------|:--------------|:--------------|:----------------|
| sil_pca50    | 1.556 ± 0.246 | 0.167 ± 0.033 | 1.200 ± 0.260 | 0.855 ± 0.008   |
| sil_pool     | 0.611 ± 0.530 | 0.000 ± 0.000 | 0.611 ± 0.530 | 0.885 ± 0.019   |
| sil_pool_tol | 0.633 ± 0.520 | 0.011 ± 0.019 | 0.611 ± 0.558 | 0.884 ± 0.020   |

## Per class (mean over seeds): K-hat and ACC own

|                                                                 |   ('k', 'sil_pca50') |   ('k', 'sil_pool') |   ('k', 'sil_pool_tol') |   ('acc_own', 'sil_pca50') |   ('acc_own', 'sil_pool') |   ('acc_own', 'sil_pool_tol') |
|:----------------------------------------------------------------|---------------------:|--------------------:|------------------------:|---------------------------:|--------------------------:|------------------------------:|
| ('serpentes', 8)                                                |                8.333 |               8.667 |                   8.667 |                      0.824 |                     0.807 |                         0.807 |
| ('passerine, passeriform bird', 8)                              |                8.667 |               8.667 |                   8.667 |                      0.936 |                     0.936 |                         0.936 |
| ('saurian', 8)                                                  |                7     |               8.667 |                   8.667 |                      0.843 |                     0.845 |                         0.845 |
| ('arachnid, arachnoid', 8)                                      |                8.667 |               8.667 |                   8.667 |                      0.875 |                     0.872 |                         0.872 |
| ('aquatic bird', 8)                                             |               10     |               8.667 |                   8.667 |                      0.863 |                     0.912 |                         0.912 |
| ('crustacean', 8)                                               |                7.333 |               8.667 |                   8.667 |                      0.827 |                     0.855 |                         0.855 |
| ('carnivore', 8)                                                |                8     |               8     |                   8     |                      0.986 |                     0.986 |                         0.986 |
| ('insect', 8)                                                   |                9     |               8.667 |                   8.667 |                      0.92  |                     0.937 |                         0.937 |
| ('ungulate, hoofed mammal', 8)                                  |                9     |               8.667 |                   8.667 |                      0.948 |                     0.96  |                         0.96  |
| ('primate', 8)                                                  |                9     |               8.667 |                   8.667 |                      0.875 |                     0.888 |                         0.888 |
| ('bony fish', 8)                                                |               10     |               8.667 |                   8.667 |                      0.901 |                     0.924 |                         0.924 |
| ('barrier', 8)                                                  |                8     |               8.667 |                   8.667 |                      0.934 |                     0.902 |                         0.902 |
| ('building, edifice', 8)                                        |               10     |               8.667 |                   8.667 |                      0.854 |                     0.866 |                         0.866 |
| ('electronic equipment', 8)                                     |                8.333 |               8.667 |                   8.667 |                      0.911 |                     0.897 |                         0.897 |
| ('footwear, legwear', 8)                                        |                8     |               8.667 |                   8.667 |                      0.916 |                     0.876 |                         0.876 |
| ('garment', 8)                                                  |                9.333 |               8.667 |                   8.667 |                      0.895 |                     0.91  |                         0.91  |
| ('headdress, headgear', 8)                                      |                8.333 |               8.667 |                   8.667 |                      0.922 |                     0.908 |                         0.908 |
| ('home appliance, household appliance', 8)                      |               11     |               8.333 |                   8.667 |                      0.777 |                     0.883 |                         0.859 |
| ('kitchen utensil', 8)                                          |               10.667 |               8.667 |                   8.667 |                      0.769 |                     0.874 |                         0.874 |
| ('measuring instrument, measuring system, measuring device', 8) |                6.667 |               8     |                   7.667 |                      0.797 |                     0.822 |                         0.823 |
| ('motor vehicle, automotive vehicle', 8)                        |               10.667 |               8.667 |                   8.667 |                      0.734 |                     0.805 |                         0.805 |
| ('musical instrument, instrument', 8)                           |                8.667 |               8.667 |                   8.667 |                      0.932 |                     0.932 |                         0.932 |
| ('neckwear', 8)                                                 |                8     |               8.667 |                   8.667 |                      0.935 |                     0.908 |                         0.908 |
| ('sports equipment', 8)                                         |                9     |               8.667 |                   8.667 |                      0.851 |                     0.879 |                         0.879 |
| ('tableware', 8)                                                |                9.333 |               8.667 |                   8.667 |                      0.829 |                     0.851 |                         0.851 |
| ('tool', 8)                                                     |                7     |               8.667 |                   8.667 |                      0.854 |                     0.897 |                         0.897 |
| ('vessel, watercraft', 8)                                       |               11.667 |               8.667 |                   8.667 |                      0.694 |                     0.819 |                         0.819 |
| ('dish', 8)                                                     |                9.333 |               8.667 |                   8.667 |                      0.866 |                     0.897 |                         0.897 |
| ('vegetable, veggie, veg', 8)                                   |               20     |               8.667 |                   9     |                      0.518 |                     0.852 |                         0.838 |
| ('fruit', 8)                                                    |                7     |               8.667 |                   8.333 |                      0.866 |                     0.851 |                         0.844 |
