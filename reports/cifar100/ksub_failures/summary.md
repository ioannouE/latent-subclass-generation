# ksub failures on test: cifar100

Written at git `ba1a68ae3c6a2b5f3864cbbee3a9ff46207d4421-dirty` from `configs/ksub_failures_cifar100.yaml`; seeds [0, 1, 2]. **90 conflicting images ({'train': 68, 'val': 5, 'test': 17})
are excluded from every split.** Runs (cluster file stem / feature stem): `DINOv3-L k-means` = ksub_frozen_large / dinov3_large; `ksub sub_var_coarse01` = ksub_sub_var_coarse01_large / ksub_sub_var_coarse01_large_s{seed}; `ksub sub_var` = ksub_sub_var_large / ksub_sub_var_large_s{seed}; `ksub sub_var b1280` = ksub_sub_var_large_b1280 / ksub_sub_var_large_b1280_s{seed}; `ksub sub_var_coarse01 re-cluster` = ksub_sub_var_coarse01_large_recluster / ksub_sub_var_coarse01_large_recluster_s{seed}. ksub runs: the four ksub runs with the highest test ACC own. All were scored on test with settings fixed in advance and are not ranked; they are picked here for diagnosis only, not model selection. Reference: frozen DINOv3-L clustered with K_c by k-means (diffusion maps were not run on CIFAR-100).

Matched share = share of a subclass's test images in its Hungarian-matched own cluster; failed = < 0.5. Category against
`DINOv3-L k-means`: run only = the run fails and the reference does not; shared = both fail; fixed = only the reference fails.
Partner = the other subclass with most images in the subclass's largest own cluster (seed 0). kNN coarse = kNN@20 on train.

## ACC own per coarse class (mean over seeds)

| coarse_name                    |   DINOv3-L k-means |   ksub sub_var_coarse01 |   ksub sub_var |   ksub sub_var b1280 |   ksub sub_var_coarse01 re-cluster |
|:-------------------------------|-------------------:|------------------------:|---------------:|---------------------:|-----------------------------------:|
| aquatic_mammals                |              0.78  |                   0.758 |          0.767 |                0.749 |                              0.779 |
| fish                           |              0.948 |                   0.951 |          0.951 |                0.953 |                              0.947 |
| flowers                        |              0.956 |                   0.967 |          0.965 |                0.965 |                              0.965 |
| food_containers                |              0.902 |                   0.895 |          0.887 |                0.886 |                              0.887 |
| fruit_and_vegetables           |              0.982 |                   0.977 |          0.977 |                0.981 |                              0.979 |
| household_electrical_devices   |              0.924 |                   0.943 |          0.949 |                0.934 |                              0.926 |
| household_furniture            |              0.906 |                   0.925 |          0.928 |                0.927 |                              0.928 |
| insects                        |              0.926 |                   0.945 |          0.943 |                0.944 |                              0.94  |
| large_carnivores               |              0.938 |                   0.947 |          0.963 |                0.962 |                              0.933 |
| large_man-made_outdoor_things  |              0.922 |                   0.943 |          0.935 |                0.939 |                              0.94  |
| large_natural_outdoor_scenes   |              0.898 |                   0.901 |          0.894 |                0.887 |                              0.899 |
| large_omnivores_and_herbivores |              0.992 |                   0.99  |          0.985 |                0.985 |                              0.988 |
| medium_mammals                 |              0.952 |                   0.976 |          0.969 |                0.969 |                              0.972 |
| non-insect_invertebrates       |              0.96  |                   0.969 |          0.962 |                0.963 |                              0.963 |
| people                         |              0.639 |                   0.718 |          0.726 |                0.72  |                              0.685 |
| reptiles                       |              0.97  |                   0.98  |          0.977 |                0.98  |                              0.981 |
| small_mammals                  |              0.804 |                   0.886 |          0.875 |                0.798 |                              0.818 |
| trees                          |              0.697 |                   0.747 |          0.743 |                0.749 |                              0.739 |
| vehicles_1                     |              0.978 |                   0.983 |          0.982 |                0.981 |                              0.983 |
| vehicles_2                     |              0.96  |                   0.962 |          0.96  |                0.963 |                              0.959 |

## Own clusters K per coarse class (mean over seeds; all splits)

| coarse_name                    |   K_c |   DINOv3-L k-means |   ksub sub_var_coarse01 |   ksub sub_var |   ksub sub_var b1280 |   ksub sub_var_coarse01 re-cluster |
|:-------------------------------|------:|-------------------:|------------------------:|---------------:|---------------------:|-----------------------------------:|
| aquatic_mammals                |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| fish                           |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| flowers                        |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| food_containers                |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| fruit_and_vegetables           |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| household_electrical_devices   |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| household_furniture            |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| insects                        |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| large_carnivores               |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| large_man-made_outdoor_things  |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| large_natural_outdoor_scenes   |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| large_omnivores_and_herbivores |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| medium_mammals                 |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| non-insect_invertebrates       |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| people                         |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| reptiles                       |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| small_mammals                  |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| trees                          |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| vehicles_1                     |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |
| vehicles_2                     |     5 |                  5 |                       5 |              5 |                    5 |                                  5 |

## Subclasses per category

| run                              |   fixed |   ok |   run only |   shared |
|:---------------------------------|--------:|-----:|-----------:|---------:|
| DINOv3-L k-means                 |       0 |   96 |          0 |        4 |
| ksub sub_var_coarse01            |       2 |   95 |          1 |        2 |
| ksub sub_var                     |       2 |   95 |          1 |        2 |
| ksub sub_var b1280               |       1 |   96 |          0 |        3 |
| ksub sub_var_coarse01 re-cluster |       2 |   95 |          1 |        2 |

## ksub sub_var_coarse01: largest losses against DINOv3-L k-means

| coarse_name   | fine_name   |   n |   ref |   matched | seeds          | partner_name   |
|:--------------|:------------|----:|------:|----------:|:---------------|:---------------|
| people        | boy         | 100 | 0.577 |     0.453 | 0.47 0.47 0.42 | girl           |

## ksub sub_var_coarse01: hardest shared failures

| coarse_name     | fine_name   |   n |   ref |   matched | seeds          | partner_name   |
|:----------------|:------------|----:|------:|----------:|:---------------|:---------------|
| aquatic_mammals | otter       |  98 | 0.398 |     0.265 | 0.30 0.22 0.28 | beaver         |
| people          | girl        |  99 | 0.32  |     0.424 | 0.37 0.41 0.48 | boy            |

## ksub sub_var_coarse01: most frequent coarse confusions (kNN@20, share of the true class)

| true_name                    | pred_name                     |   rate |   rate_ref |
|:-----------------------------|:------------------------------|-------:|-----------:|
| large_natural_outdoor_scenes | trees                         | 0.0393 |     0.07   |
| aquatic_mammals              | small_mammals                 | 0.0202 |     0.0121 |
| medium_mammals               | small_mammals                 | 0.02   |     0.0301 |
| large_natural_outdoor_scenes | large_man-made_outdoor_things | 0.018  |     0.018  |
