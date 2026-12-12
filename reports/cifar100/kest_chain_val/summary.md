# Label-free K estimators on frozen dinov3_large (cifar100, K-hat on train, ACC own on val)

Provenance: git `9e568262e499ca676578ee3bbc2f160ef19ea32c-dirty`, config `configs/kest_chain_cifar100.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Conflicting images excluded from every split:** {'train': 68, 'val': 5, 'test': 17} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout. Fine labels are used for scoring only.

Estimators: {"current_stability": {"criterion": "stability", "n_splits": 10}, "chain": {"criterion": "chain", "pcs": null, "k_max": 150, "t": 32}, "chain_half": {"criterion": "chain", "pcs": null, "k_max": 150, "t": 16}, "chain_double": {"criterion": "chain", "pcs": null, "k_max": 150, "t": 64}}

| estimator         | K err         | under         | bias           | ACC own (val)   |
|:------------------|:--------------|:--------------|:---------------|:----------------|
| current_stability | 0.850 ± 0.050 | 0.383 ± 0.029 | -0.750 ± 0.180 | 0.792 ± 0.014   |
| chain             | 2.033 ± 0.029 | 0.200 ± 0.000 | 1.267 ± 0.029  | 0.752 ± 0.003   |
| chain_half        | 4.733 ± 0.029 | 0.000 ± 0.000 | 4.733 ± 0.029  | 0.651 ± 0.001   |
| chain_double      | 1.583 ± 0.029 | 0.567 ± 0.029 | -0.783 ± 0.104 | 0.703 ± 0.008   |

## Per class (mean over seeds): K-hat and ACC own

|                                       |   ('k', 'current_stability') |   ('k', 'chain') |   ('k', 'chain_half') |   ('k', 'chain_double') |   ('acc_own', 'current_stability') |   ('acc_own', 'chain') |   ('acc_own', 'chain_half') |   ('acc_own', 'chain_double') |
|:--------------------------------------|-----------------------------:|-----------------:|----------------------:|------------------------:|-----------------------------------:|-----------------------:|----------------------------:|------------------------------:|
| ('aquatic_mammals', 5)                |                        2     |            7     |                12.667 |                   2.667 |                              0.405 |                  0.729 |                       0.545 |                         0.521 |
| ('fish', 5)                           |                        5     |            8     |                11     |                   7     |                              0.92  |                  0.664 |                       0.516 |                         0.739 |
| ('flowers', 5)                        |                        5     |            6     |                 8.333 |                   4     |                              0.96  |                  0.873 |                       0.745 |                         0.784 |
| ('food_containers', 5)                |                        2.333 |            6     |                 8.333 |                   2     |                              0.453 |                  0.808 |                       0.651 |                         0.396 |
| ('fruit_and_vegetables', 5)           |                        4.667 |            9.667 |                13     |                   7     |                              0.916 |                  0.692 |                       0.576 |                         0.8   |
| ('household_electrical_devices', 5)   |                        5     |           11.333 |                15     |                   7.333 |                              0.916 |                  0.6   |                       0.507 |                         0.793 |
| ('household_furniture', 5)            |                        4.667 |            8     |                12.333 |                   4     |                              0.856 |                  0.708 |                       0.549 |                         0.728 |
| ('insects', 5)                        |                        5     |            8     |                13.667 |                   5.333 |                              0.912 |                  0.765 |                       0.564 |                         0.889 |
| ('large_carnivores', 5)               |                        5     |            5     |                 7.333 |                   4     |                              0.952 |                  0.952 |                       0.791 |                         0.78  |
| ('large_man-made_outdoor_things', 5)  |                        5.667 |            7     |                11     |                   5     |                              0.892 |                  0.819 |                       0.571 |                         0.933 |
| ('large_natural_outdoor_scenes', 5)   |                        4.667 |            3     |                 6     |                   1     |                              0.837 |                  0.552 |                       0.777 |                         0.2   |
| ('large_omnivores_and_herbivores', 5) |                        5     |            5     |                 6.333 |                   5.333 |                              1     |                  1     |                       0.909 |                         0.979 |
| ('medium_mammals', 5)                 |                        4     |            8     |                10     |                   4.667 |                              0.78  |                  0.76  |                       0.663 |                         0.908 |
| ('non-insect_invertebrates', 5)       |                        3.667 |            4     |                 8     |                   4     |                              0.611 |                  0.792 |                       0.765 |                         0.792 |
| ('people', 5)                         |                        3.667 |            1.333 |                 5.667 |                   1     |                              0.582 |                  0.26  |                       0.648 |                         0.201 |
| ('reptiles', 5)                       |                        5     |            5     |                 7     |                   4     |                              0.968 |                  0.968 |                       0.804 |                         0.772 |
| ('small_mammals', 5)                  |                        2.667 |            4     |                 5     |                   3     |                              0.527 |                  0.78  |                       0.792 |                         0.592 |
| ('trees', 5)                          |                        2     |            5     |                 9     |                   2     |                              0.402 |                  0.742 |                       0.529 |                         0.402 |
| ('vehicles_1', 5)                     |                        5     |            7     |                14     |                   6     |                              0.992 |                  0.807 |                       0.487 |                         0.892 |
| ('vehicles_2', 5)                     |                        5     |            7     |                11     |                   5     |                              0.96  |                  0.776 |                       0.639 |                         0.96  |
