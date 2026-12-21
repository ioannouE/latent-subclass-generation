# ksub (known-K subclass baseline): cifar100, frozen dinov3_large, test

**K unknown**: every run uses a label-free K-hat per coarse class, estimated per seed on the frozen train features (estimate_k {'criterion': 'stability', 'n_splits': 10}, k_max 60); trained with ceil(k_over x K-hat) prototypes (K train), final assignment with K-hat re-estimated on the trained train z (k_max 60; K) (fine labels are otherwise used for evaluation only).
Provenance: summary written at git `5dc9576e3231fb45a6e5108f6151d1b8f52b1a98-dirty` from `configs/ksub_cifar100_kest_test.yaml`; training git ['be67263f63f1e07c41f00580da26e826aee32598-dirty'], R1-R5 git ['5dc9576e3231fb45a6e5108f6151d1b8f52b1a98-dirty'];
seeds [0, 1, 2]; dataset manifest `1cf015739e9b592dcee9dfbf0050118bced8343b8aa77ea080a6f27d1c394038`. **90 conflicting images ({'train': 68, 'val': 5, 'test': 17}) are excluded from every split**
(the `cifar100` exclusion list, configs/labels.yaml). Per-run R1-R5 (with CIs): `<run>_32/`; per seed: `summary.csv`.

Mean ± std over seeds of macro means over coarse classes. kNN coarse / probe coarse = R1 kNN@20 / linear probe; Recall@1 / fine probe = R2 within class; ACC / NMI oracle K = R2 k-means with K_c on z (per-class
PCA-50); ACC / NMI K-hat (R2) = R2's own label-free k-means (silhouette K-hat, k_max 60; not the run's readout); d0/d1, d1/d2 = R3; var ratio = R4; ARI boot = R5; ACC own = Hungarian ACC of the model's own assignment argmax_g r_ig (frozen:
nearest k-means centroid of the train features), with the run's own K; K err = mean |K - K_c| over classes; K (per class) = mean over seeds. Classes with K_c = 1 are left out of the clustering columns.

| run    | kNN coarse    | probe coarse   | Recall@1      | fine probe    | ACC oracle K   | NMI oracle K   | ACC K-hat (R2)   | NMI K-hat (R2)   | d0/d1         | d1/d2         | var ratio     | ARI boot      | ACC own       | K err         |
|:-------|:--------------|:---------------|:--------------|:--------------|:---------------|:---------------|:-----------------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| frozen | 0.964 ± 0.000 | 0.966 ± 0.000  | 0.923 ± 0.000 | 0.961 ± 0.000 | 0.892 ± 0.000  | 0.800 ± 0.000  | 0.774 ± 0.000    | 0.763 ± 0.000    | 0.733 ± 0.000 | 0.921 ± 0.000 | 0.773 ± 0.000 | 0.891 ± 0.000 | 0.791 ± 0.015 | 0.850 ± 0.050 |
| a1     | 0.968 ± 0.000 | 0.945 ± 0.016  | 0.905 ± 0.003 | 0.931 ± 0.004 | 0.809 ± 0.012  | 0.751 ± 0.019  | 0.801 ± 0.017    | 0.781 ± 0.015    | 0.710 ± 0.007 | 0.966 ± 0.006 | 0.753 ± 0.006 | 0.880 ± 0.027 | 0.796 ± 0.011 | 0.850 ± 0.050 |

## Per class (mean over seeds; all metrics: `per_class.csv`)

| coarse_name                    |   K_c |   n_test |   frozen ACC oracle K |   a1 ACC oracle K |   frozen ACC K-hat (R2) |   a1 ACC K-hat (R2) |   frozen ACC own |   a1 ACC own |   frozen K |   a1 K |   frozen K train |   a1 K train |
|:-------------------------------|------:|---------:|----------------------:|------------------:|------------------------:|--------------------:|-----------------:|-------------:|-----------:|-------:|-----------------:|-------------:|
| aquatic_mammals                |     5 |      494 |                 0.83  |             0.416 |                   0.405 |               0.403 |            0.405 |        0.404 |      2     |  2     |            2     |        2     |
| fish                           |     5 |      500 |                 0.95  |             0.946 |                   0.95  |               0.946 |            0.948 |        0.949 |      5     |  5     |            5     |        5     |
| flowers                        |     5 |      500 |                 0.958 |             0.967 |                   0.958 |               0.967 |            0.956 |        0.969 |      5     |  5     |            5     |        5     |
| food_containers                |     5 |      500 |                 0.854 |             0.495 |                   0.758 |               0.455 |            0.451 |        0.455 |      2.333 |  2.333 |            2.333 |        2.333 |
| fruit_and_vegetables           |     5 |      499 |                 0.982 |             0.923 |                   0.858 |               0.919 |            0.919 |        0.921 |      4.667 |  4.667 |            4.667 |        4.667 |
| household_electrical_devices   |     5 |      500 |                 0.906 |             0.931 |                   0.878 |               0.931 |            0.924 |        0.933 |      5     |  5     |            5     |        5     |
| household_furniture            |     5 |      500 |                 0.904 |             0.857 |                   0.524 |               0.862 |            0.841 |        0.864 |      4.667 |  4.667 |            4.667 |        4.667 |
| insects                        |     5 |      500 |                 0.92  |             0.941 |                   0.746 |               0.941 |            0.926 |        0.942 |      5     |  5     |            5     |        5     |
| large_carnivores               |     5 |      500 |                 0.914 |             0.953 |                   0.834 |               0.953 |            0.938 |        0.955 |      5     |  5     |            5     |        5     |
| large_man-made_outdoor_things  |     5 |      500 |                 0.91  |             0.949 |                   0.754 |               0.917 |            0.887 |        0.892 |      5.667 |  4.667 |            5.667 |        5.667 |
| large_natural_outdoor_scenes   |     5 |      500 |                 0.906 |             0.841 |                   0.85  |               0.856 |            0.847 |        0.853 |      4.667 |  4.667 |            4.667 |        4.667 |
| large_omnivores_and_herbivores |     5 |      500 |                 0.988 |             0.988 |                   0.988 |               0.988 |            0.992 |        0.989 |      5     |  5     |            5     |        5     |
| medium_mammals                 |     5 |      499 |                 0.908 |             0.78  |                   0.739 |               0.778 |            0.778 |        0.784 |      4     |  4     |            4     |        4     |
| non-insect_invertebrates       |     5 |      498 |                 0.894 |             0.678 |                   0.767 |               0.616 |            0.606 |        0.523 |      3.667 |  2.667 |            3.667 |        3.667 |
| people                         |     5 |      496 |                 0.643 |             0.605 |                   0.571 |               0.633 |            0.57  |        0.632 |      3.667 |  3.667 |            3.667 |        3.667 |
| reptiles                       |     5 |      500 |                 0.978 |             0.987 |                   0.978 |               0.987 |            0.97  |        0.983 |      5     |  5     |            5     |        5     |
| small_mammals                  |     5 |      499 |                 0.844 |             0.537 |                   0.723 |               0.524 |            0.522 |        0.522 |      2.667 |  2.667 |            2.667 |        2.667 |
| trees                          |     5 |      499 |                 0.603 |             0.444 |                   0.401 |               0.401 |            0.401 |        0.401 |      2     |  2     |            2     |        2     |
| vehicles_1                     |     5 |      499 |                 0.982 |             0.982 |                   0.9   |               0.982 |            0.978 |        0.983 |      5     |  5     |            5     |        5     |
| vehicles_2                     |     5 |      500 |                 0.958 |             0.963 |                   0.898 |               0.963 |            0.96  |        0.961 |      5     |  5     |            5     |        5     |
