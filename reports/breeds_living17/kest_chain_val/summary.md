# Label-free K estimators on frozen dinov3_large (breeds_living17, K-hat on train, ACC own on val)

Provenance: git `9e568262e499ca676578ee3bbc2f160ef19ea32c-dirty`, config `configs/kest_chain_breeds_living17.yaml`, seeds [0, 1, 2], k_max 60 unless set per estimator. **Conflicting images excluded from every split:** {'train': 1032, 'val': 106, 'test': 77} (conflicting images (same photo under different fine labels) are left out of every split).

Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's frozen readout. Fine labels are used for scoring only.

Estimators: {"current_sil_full": {"pcs": null}, "chain": {"criterion": "chain", "pcs": null, "k_max": 150, "t": 64}, "chain_half": {"criterion": "chain", "pcs": null, "k_max": 150, "t": 32}, "chain_double": {"criterion": "chain", "pcs": null, "k_max": 150, "t": 128}}

| estimator        | K err         | under         | bias           | ACC own (val)   |
|:-----------------|:--------------|:--------------|:---------------|:----------------|
| current_sil_full | 1.000 ± 0.204 | 0.176 ± 0.000 | 0.569 ± 0.180  | 0.799 ± 0.013   |
| chain            | 2.392 ± 0.034 | 0.020 ± 0.034 | 2.353 ± 0.059  | 0.750 ± 0.004   |
| chain_half       | 7.490 ± 0.136 | 0.000 ± 0.000 | 7.490 ± 0.136  | 0.515 ± 0.004   |
| chain_double     | 0.922 ± 0.034 | 0.412 ± 0.000 | -0.098 ± 0.034 | 0.778 ± 0.009   |

## Per class (mean over seeds): K-hat and ACC own

|                                                               |   ('k', 'current_sil_full') |   ('k', 'chain') |   ('k', 'chain_half') |   ('k', 'chain_double') |   ('acc_own', 'current_sil_full') |   ('acc_own', 'chain') |   ('acc_own', 'chain_half') |   ('acc_own', 'chain_double') |
|:--------------------------------------------------------------|----------------------------:|-----------------:|----------------------:|------------------------:|----------------------------------:|-----------------------:|----------------------------:|------------------------------:|
| ('salamander', 4)                                             |                       4     |            5     |                 8.333 |                   4     |                             0.907 |                  0.856 |                       0.631 |                         0.907 |
| ('turtle', 4)                                                 |                       4     |            6     |                12.667 |                   4     |                             0.863 |                  0.682 |                       0.426 |                         0.863 |
| ('lizard', 4)                                                 |                       5     |            4     |                 6.667 |                   4     |                             0.886 |                  0.948 |                       0.806 |                         0.948 |
| ('snake, serpent, ophidian', 4)                               |                       5     |            4     |                 8.333 |                   3     |                             0.819 |                  0.859 |                       0.56  |                         0.747 |
| ('spider', 4)                                                 |                       3     |            6.667 |                 9.667 |                   4     |                             0.614 |                  0.722 |                       0.55  |                         0.849 |
| ('grouse', 4)                                                 |                       6.667 |            9.667 |                13.333 |                   6     |                             0.708 |                  0.544 |                       0.462 |                         0.762 |
| ('parrot', 4)                                                 |                       4     |            8     |                14     |                   4     |                             0.985 |                  0.71  |                       0.427 |                         0.985 |
| ('crab', 4)                                                   |                       4     |            6     |                11     |                   2.333 |                             0.871 |                  0.669 |                       0.433 |                         0.556 |
| ('dog, domestic dog, Canis familiaris', 4)                    |                       4     |            5     |                12.667 |                   4     |                             0.979 |                  0.927 |                       0.49  |                         0.979 |
| ('wolf', 4)                                                   |                       2.333 |            3.667 |                 8     |                   2     |                             0.525 |                  0.828 |                       0.647 |                         0.444 |
| ('fox', 4)                                                    |                       3     |            4     |                 6     |                   3     |                             0.687 |                  0.807 |                       0.675 |                         0.687 |
| ('domestic cat, house cat, Felis domesticus, Felis catus', 4) |                       4.667 |            5     |                12     |                   3     |                             0.767 |                  0.803 |                       0.417 |                         0.729 |
| ('bear', 4)                                                   |                       4     |            6     |                 8     |                   3     |                             0.956 |                  0.788 |                       0.573 |                         0.74  |
| ('beetle', 4)                                                 |                       4     |            6     |                11     |                   3     |                             0.871 |                  0.78  |                       0.516 |                         0.726 |
| ('butterfly', 4)                                              |                       5.333 |           15     |                29     |                   8     |                             0.737 |                  0.412 |                       0.27  |                         0.611 |
| ('ape', 4)                                                    |                       4     |            4     |                 8     |                   4     |                             0.973 |                  0.973 |                       0.543 |                         0.973 |
| ('monkey', 4)                                                 |                      10.667 |           10     |                16.667 |                   5     |                             0.435 |                  0.436 |                       0.321 |                         0.722 |
