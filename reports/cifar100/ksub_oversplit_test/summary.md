# ksub (known-K subclass baseline): cifar100, frozen dinov3_large, test

**K unknown**: every run uses a label-free K-hat per coarse class, estimated per seed on the frozen train features (estimate_k silhouette, k_max 60); trained with ceil(k_over x K-hat) prototypes (K train), final assignment with K-hat re-estimated on the trained train z (k_max 25; K) (fine labels are otherwise used for evaluation only).
Provenance: summary written at git `5dc9576e3231fb45a6e5108f6151d1b8f52b1a98-dirty` from `configs/ksub_cifar100_oversplit_test.yaml`; training git ['cebd55e363086b7e8a032e2a88dff732edba540e-dirty'], R1-R5 git ['5dc9576e3231fb45a6e5108f6151d1b8f52b1a98-dirty'];
seeds [0, 1, 2]; dataset manifest `1cf015739e9b592dcee9dfbf0050118bced8343b8aa77ea080a6f27d1c394038`. **90 conflicting images ({'train': 68, 'val': 5, 'test': 17}) are excluded from every split**
(the `cifar100` exclusion list, configs/labels.yaml). Per-run R1-R5 (with CIs): `<run>_32/`; per seed: `summary.csv`.

Mean ± std over seeds of macro means over coarse classes. kNN coarse / probe coarse = R1 kNN@20 / linear probe; Recall@1 / fine probe = R2 within class; ACC / NMI oracle K = R2 k-means with K_c on z (per-class
PCA-50); ACC / NMI K-hat (R2) = R2's own label-free k-means (silhouette K-hat, k_max 60; not the run's readout); d0/d1, d1/d2 = R3; var ratio = R4; ARI boot = R5; ACC own = Hungarian ACC of the model's own assignment argmax_g r_ig (frozen:
nearest k-means centroid of the train features), with the run's own K; K err = mean |K - K_c| over classes; K (per class) = mean over seeds. Classes with K_c = 1 are left out of the clustering columns.

| run    | kNN coarse    | probe coarse   | Recall@1      | fine probe    | ACC oracle K   | NMI oracle K   | ACC K-hat (R2)   | NMI K-hat (R2)   | d0/d1         | d1/d2         | var ratio     | ARI boot      | ACC own       | K err         |
|:-------|:--------------|:---------------|:--------------|:--------------|:---------------|:---------------|:-----------------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| frozen | 0.964 ± 0.000 | 0.966 ± 0.000  | 0.923 ± 0.000 | 0.961 ± 0.000 | 0.892 ± 0.000  | 0.800 ± 0.000  | 0.774 ± 0.000    | 0.763 ± 0.000    | 0.733 ± 0.000 | 0.921 ± 0.000 | 0.773 ± 0.000 | 0.891 ± 0.000 | 0.725 ± 0.007 | 2.750 ± 0.265 |
| a1     | 0.965 ± 0.001 | 0.949 ± 0.002  | 0.917 ± 0.002 | 0.943 ± 0.001 | 0.853 ± 0.001  | 0.782 ± 0.001  | 0.829 ± 0.000    | 0.801 ± 0.003    | 0.689 ± 0.001 | 0.959 ± 0.001 | 0.734 ± 0.001 | 0.914 ± 0.009 | 0.789 ± 0.009 | 1.367 ± 0.104 |

## Per class (mean over seeds; all metrics: `per_class.csv`)

| coarse_name                    |   K_c |   n_test |   frozen ACC oracle K |   a1 ACC oracle K |   frozen ACC K-hat (R2) |   a1 ACC K-hat (R2) |   frozen ACC own |   a1 ACC own |   frozen K |   a1 K |   frozen K train |   a1 K train |
|:-------------------------------|------:|---------:|----------------------:|------------------:|------------------------:|--------------------:|-----------------:|-------------:|-----------:|-------:|-----------------:|-------------:|
| aquatic_mammals                |     5 |      494 |                 0.83  |             0.42  |                   0.405 |               0.402 |            0.405 |        0.403 |      2     |  2     |            2     |        2     |
| fish                           |     5 |      500 |                 0.95  |             0.872 |                   0.95  |               0.874 |            0.802 |        0.834 |      7     |  7     |            7     |        7     |
| flowers                        |     5 |      500 |                 0.958 |             0.929 |                   0.958 |               0.848 |            0.817 |        0.855 |      6.333 |  6     |            6.333 |        6.333 |
| food_containers                |     5 |      500 |                 0.854 |             0.803 |                   0.758 |               0.753 |            0.755 |        0.753 |      4     |  4     |            4     |        4     |
| fruit_and_vegetables           |     5 |      499 |                 0.982 |             0.977 |                   0.858 |               0.977 |            0.982 |        0.977 |      5     |  5     |            5     |        5     |
| household_electrical_devices   |     5 |      500 |                 0.906 |             0.884 |                   0.878 |               0.829 |            0.813 |        0.807 |      7.333 |  7.333 |            7.333 |        7.333 |
| household_furniture            |     5 |      500 |                 0.904 |             0.933 |                   0.524 |               0.933 |            0.457 |        0.731 |     14.333 |  7.333 |           14.333 |       14.333 |
| insects                        |     5 |      500 |                 0.92  |             0.962 |                   0.746 |               0.962 |            0.585 |        0.917 |     12.667 |  5.667 |           12.667 |       12.667 |
| large_carnivores               |     5 |      500 |                 0.914 |             0.95  |                   0.834 |               0.95  |            0.938 |        0.951 |      5     |  5     |            5     |        5     |
| large_man-made_outdoor_things  |     5 |      500 |                 0.91  |             0.966 |                   0.754 |               0.867 |            0.816 |        0.865 |      7     |  6     |            7     |        7     |
| large_natural_outdoor_scenes   |     5 |      500 |                 0.906 |             0.905 |                   0.85  |               0.905 |            0.898 |        0.9   |      5     |  5     |            5     |        5     |
| large_omnivores_and_herbivores |     5 |      500 |                 0.988 |             0.988 |                   0.988 |               0.988 |            0.992 |        0.987 |      5     |  5     |            5     |        5     |
| medium_mammals                 |     5 |      499 |                 0.908 |             0.88  |                   0.739 |               0.794 |            0.775 |        0.821 |      7     |  6     |            7     |        7     |
| non-insect_invertebrates       |     5 |      498 |                 0.894 |             0.954 |                   0.767 |               0.954 |            0.752 |        0.817 |      7     |  6.667 |            7     |        7     |
| people                         |     5 |      496 |                 0.643 |             0.676 |                   0.571 |               0.7   |            0.348 |        0.702 |     14     |  4     |           20     |       20     |
| reptiles                       |     5 |      500 |                 0.978 |             0.983 |                   0.978 |               0.983 |            0.97  |        0.98  |      5     |  5     |            5     |        5     |
| small_mammals                  |     5 |      499 |                 0.844 |             0.596 |                   0.723 |               0.587 |            0.583 |        0.587 |      3     |  3     |            3     |        3     |
| trees                          |     5 |      499 |                 0.603 |             0.45  |                   0.401 |               0.401 |            0.401 |        0.401 |      2     |  2     |            2     |        2     |
| vehicles_1                     |     5 |      499 |                 0.982 |             0.982 |                   0.9   |               0.982 |            0.515 |        0.607 |     12.333 |  9.333 |           12.333 |       12.333 |
| vehicles_2                     |     5 |      500 |                 0.958 |             0.949 |                   0.898 |               0.891 |            0.892 |        0.889 |      6     |  6     |            6     |        6     |
