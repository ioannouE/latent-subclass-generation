# ksub failures on test: breeds_living17

Written at git `5a6d79667ad46f778c7b5b7995c9cb116a996271-dirty` from `configs/ksub_failures_breeds_living17.yaml`; seeds [0, 1, 2]. **1215 conflicting images ({'train': 1032, 'val': 106, 'test': 77})
are excluded from every split.** Runs (cluster file stem / feature stem): `DINOv3-L known K` = ksub_frozen_large / dinov3_large; `DINOv3-L unknown K` = ksub_frozen_large_khat / dinov3_large; `ksub known K` = ksub_ta0025_large / ksub_ta0025_large_s{seed}; `ksub a2f` = ksub_a2f_large_khat / ksub_a2f_large_khat_s{seed}; `ksub a1` = ksub_a1_large_khat / ksub_a1_large_khat_s{seed}. Known K: ta0025 (the val choice of the sweep). Unknown K (estimator sil_full, the val choice): a2f (2 x K-hat training, frozen K-hat readout) and a1 (K-hat training, K-hat re-estimated on trained z). References: frozen DINOv3-L k-means with K_c and with the same K-hat. All runs were fixed before this analysis; nothing is chosen here.

Matched share = share of a subclass's test images in its Hungarian-matched own cluster; failed = < 0.5. Category against
`DINOv3-L known K`: run only = the run fails and the reference does not; shared = both fail; fixed = only the reference fails.
Partner = the other subclass with most images in the subclass's largest own cluster (seed 0). kNN coarse = kNN@20 on train.

## ACC own per coarse class (mean over seeds)

| coarse_name                                            |   DINOv3-L known K |   DINOv3-L unknown K |   ksub known K |   ksub a2f |   ksub a1 |
|:-------------------------------------------------------|-------------------:|---------------------:|---------------:|-----------:|----------:|
| ape                                                    |              0.945 |                0.945 |          0.947 |      0.952 |     0.948 |
| bear                                                   |              0.93  |                0.93  |          0.925 |      0.92  |     0.92  |
| beetle                                                 |              0.89  |                0.89  |          0.927 |      0.887 |     0.925 |
| butterfly                                              |              0.647 |                0.777 |          0.668 |      0.796 |     0.881 |
| crab                                                   |              0.852 |                0.852 |          0.835 |      0.832 |     0.83  |
| dog, domestic dog, Canis familiaris                    |              0.97  |                0.97  |          0.98  |      0.975 |     0.982 |
| domestic cat, house cat, Felis domesticus, Felis catus |              0.755 |                0.728 |          0.72  |      0.695 |     0.76  |
| fox                                                    |              0.797 |                0.706 |          0.821 |      0.708 |     0.708 |
| grouse                                                 |              0.93  |                0.815 |          0.933 |      0.768 |     0.88  |
| lizard                                                 |              0.925 |                0.865 |          0.932 |      0.852 |     0.877 |
| monkey                                                 |              0.724 |                0.516 |          0.708 |      0.578 |     0.722 |
| parrot                                                 |              0.99  |                0.99  |          0.997 |      0.995 |     0.993 |
| salamander                                             |              0.882 |                0.882 |          0.87  |      0.865 |     0.87  |
| snake, serpent, ophidian                               |              0.858 |                0.812 |          0.875 |      0.802 |     0.839 |
| spider                                                 |              0.906 |                0.674 |          0.924 |      0.738 |     0.683 |
| turtle                                                 |              0.848 |                0.848 |          0.88  |      0.856 |     0.882 |
| wolf                                                   |              0.811 |                0.467 |          0.804 |      0.539 |     0.456 |

## Own clusters K per coarse class (mean over seeds; all splits)

| coarse_name                                            |   K_c |   DINOv3-L known K |   DINOv3-L unknown K |   ksub known K |   ksub a2f |   ksub a1 |
|:-------------------------------------------------------|------:|-------------------:|---------------------:|---------------:|-----------:|----------:|
| ape                                                    |     4 |                  4 |                  4   |              4 |        4   |       4   |
| bear                                                   |     4 |                  4 |                  4   |              4 |        4   |       4   |
| beetle                                                 |     4 |                  4 |                  4   |              4 |        4   |       4   |
| butterfly                                              |     4 |                  4 |                  5.3 |              4 |        5.3 |       4   |
| crab                                                   |     4 |                  4 |                  4   |              4 |        4   |       4   |
| dog, domestic dog, Canis familiaris                    |     4 |                  4 |                  4   |              4 |        4   |       4   |
| domestic cat, house cat, Felis domesticus, Felis catus |     4 |                  4 |                  4.7 |              4 |        4.7 |       4   |
| fox                                                    |     4 |                  4 |                  3   |              4 |        3   |       3   |
| grouse                                                 |     4 |                  4 |                  6.7 |              4 |        6.7 |       5   |
| lizard                                                 |     4 |                  4 |                  5   |              4 |        5   |       4.7 |
| monkey                                                 |     4 |                  4 |                 10.7 |              4 |       10.7 |       5   |
| parrot                                                 |     4 |                  4 |                  4   |              4 |        4   |       4   |
| salamander                                             |     4 |                  4 |                  4   |              4 |        4   |       4   |
| snake, serpent, ophidian                               |     4 |                  4 |                  5   |              4 |        5   |       4.3 |
| spider                                                 |     4 |                  4 |                  3   |              4 |        3   |       3   |
| turtle                                                 |     4 |                  4 |                  4   |              4 |        4   |       4   |
| wolf                                                   |     4 |                  4 |                  2.3 |              4 |        2.3 |       2.3 |

## Subclasses per category

| run                |   fixed |   ok |   run only |   shared |
|:-------------------|--------:|-----:|-----------:|---------:|
| DINOv3-L known K   |       0 |   64 |          0 |        4 |
| DINOv3-L unknown K |       3 |   58 |          6 |        1 |
| ksub known K       |       2 |   62 |          2 |        2 |
| ksub a2f           |       3 |   58 |          6 |        1 |
| ksub a1            |       4 |   60 |          4 |        0 |

## ksub known K: largest losses against DINOv3-L known K

| coarse_name                                            | fine_name         |   n |   ref |   matched | seeds          | partner_name                        |
|:-------------------------------------------------------|:------------------|----:|------:|----------:|:---------------|:------------------------------------|
| butterfly                                              | cabbage butterfly |  50 |   1   |     0.493 | 0.32 0.34 0.82 | sulphur butterfly, sulfur butterfly |
| domestic cat, house cat, Felis domesticus, Felis catus | Egyptian cat      |  50 |   0.8 |     0.427 | 0.54 0.38 0.36 | tiger cat                           |

## ksub known K: hardest shared failures

| coarse_name   | fine_name                                      |   n |   ref |   matched | seeds          | partner_name                                    |
|:--------------|:-----------------------------------------------|----:|------:|----------:|:---------------|:------------------------------------------------|
| monkey        | titi, titi monkey                              |  50 | 0.32  |     0.36  | 0.40 0.32 0.36 | howler monkey, howler                           |
| wolf          | red wolf, maned wolf, Canis rufus, Canis niger |  47 | 0.489 |     0.489 | 0.49 0.49 0.49 | coyote, prairie wolf, brush wolf, Canis latrans |

## ksub known K: most frequent coarse confusions (kNN@20, share of the true class)

| true_name                           | pred_name   |   rate |   rate_ref |
|:------------------------------------|:------------|-------:|-----------:|
| fox                                 | wolf        | 0.0264 |     0.0169 |
| wolf                                | fox         | 0.0228 |     0.0211 |
| monkey                              | ape         | 0.0156 |     0.0052 |
| dog, domestic dog, Canis familiaris | wolf        | 0.0133 |     0      |
