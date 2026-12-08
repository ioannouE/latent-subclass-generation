# ksub failures on test: cifar100

Written at git `ba1a68ae3c6a2b5f3864cbbee3a9ff46207d4421-dirty` from `configs/ksub_failures_cifar100_unknown_k.yaml`; seeds [0, 1, 2]. **90 conflicting images ({'train': 68, 'val': 5, 'test': 17})
are excluded from every split.** Runs (cluster file stem / feature stem): `DINOv3-L k-means K-hat` = ksub_frozen_large_kest / dinov3_large; `ksub a1` = ksub_a1_large_kest / ksub_a1_large_kest_s{seed}; `ksub a2f` = ksub_a2f_large_merge / ksub_a2f_large_merge_s{seed}. Unknown K (K_c never read): a1 (the val choice, plug-in K-hat for training, re-estimated readout; configs/ksub_cifar100_kest_test.yaml) and a2f (2 x K-hat training, frozen K-hat readout; configs/ksub_cifar100_a2f_test.yaml). K estimator stability, k_max 60. Reference: frozen DINOv3-L, k-means with the same K-hat on train features, nearest centroid (identical in both configs). Nothing is chosen here.

Matched share = share of a subclass's test images in its Hungarian-matched own cluster; failed = < 0.5. Category against
`DINOv3-L k-means K-hat`: run only = the run fails and the reference does not; shared = both fail; fixed = only the reference fails.
Partner = the other subclass with most images in the subclass's largest own cluster (seed 0). kNN coarse = kNN@20 on train.

## ACC own per coarse class (mean over seeds)

| coarse_name                    |   DINOv3-L k-means K-hat |   ksub a1 |   ksub a2f |
|:-------------------------------|-------------------------:|----------:|-----------:|
| aquatic_mammals                |                    0.405 |     0.404 |      0.393 |
| fish                           |                    0.948 |     0.949 |      0.923 |
| flowers                        |                    0.956 |     0.969 |      0.965 |
| food_containers                |                    0.451 |     0.455 |      0.457 |
| fruit_and_vegetables           |                    0.919 |     0.921 |      0.868 |
| household_electrical_devices   |                    0.924 |     0.933 |      0.88  |
| household_furniture            |                    0.841 |     0.864 |      0.869 |
| insects                        |                    0.926 |     0.942 |      0.941 |
| large_carnivores               |                    0.938 |     0.955 |      0.931 |
| large_man-made_outdoor_things  |                    0.887 |     0.892 |      0.911 |
| large_natural_outdoor_scenes   |                    0.847 |     0.853 |      0.838 |
| large_omnivores_and_herbivores |                    0.992 |     0.989 |      0.985 |
| medium_mammals                 |                    0.778 |     0.784 |      0.774 |
| non-insect_invertebrates       |                    0.606 |     0.523 |      0.608 |
| people                         |                    0.57  |     0.632 |      0.616 |
| reptiles                       |                    0.97  |     0.983 |      0.98  |
| small_mammals                  |                    0.522 |     0.522 |      0.516 |
| trees                          |                    0.401 |     0.401 |      0.385 |
| vehicles_1                     |                    0.978 |     0.983 |      0.982 |
| vehicles_2                     |                    0.96  |     0.961 |      0.947 |

## Own clusters K per coarse class (mean over seeds; all splits)

| coarse_name                    |   K_c |   DINOv3-L k-means K-hat |   ksub a1 |   ksub a2f |
|:-------------------------------|------:|-------------------------:|----------:|-----------:|
| aquatic_mammals                |     5 |                      2   |       2   |        2   |
| fish                           |     5 |                      5   |       5   |        5   |
| flowers                        |     5 |                      5   |       5   |        5   |
| food_containers                |     5 |                      2.3 |       2.3 |        2.3 |
| fruit_and_vegetables           |     5 |                      4.7 |       4.7 |        4.7 |
| household_electrical_devices   |     5 |                      5   |       5   |        5   |
| household_furniture            |     5 |                      4.7 |       4.7 |        4.7 |
| insects                        |     5 |                      5   |       5   |        5   |
| large_carnivores               |     5 |                      5   |       5   |        5   |
| large_man-made_outdoor_things  |     5 |                      5.7 |       4.7 |        5.7 |
| large_natural_outdoor_scenes   |     5 |                      4.7 |       4.7 |        4.7 |
| large_omnivores_and_herbivores |     5 |                      5   |       5   |        5   |
| medium_mammals                 |     5 |                      4   |       4   |        4   |
| non-insect_invertebrates       |     5 |                      3.7 |       2.7 |        3.7 |
| people                         |     5 |                      3.7 |       3.7 |        3.7 |
| reptiles                       |     5 |                      5   |       5   |        5   |
| small_mammals                  |     5 |                      2.7 |       2.7 |        2.7 |
| trees                          |     5 |                      2   |       2   |        2   |
| vehicles_1                     |     5 |                      5   |       5   |        5   |
| vehicles_2                     |     5 |                      5   |       5   |        5   |

## Subclasses per category

| run                    |   fixed |   ok |   run only |   shared |
|:-----------------------|--------:|-----:|-----------:|---------:|
| DINOv3-L k-means K-hat |       0 |   84 |          0 |       16 |
| ksub a1                |       3 |   80 |          4 |       13 |
| ksub a2f               |       6 |   77 |          7 |       10 |

## ksub a1: largest losses against DINOv3-L k-means K-hat

| coarse_name              | fine_name   |   n |   ref |   matched | seeds          | partner_name   |
|:-------------------------|:------------|----:|------:|----------:|:---------------|:---------------|
| medium_mammals           | possum      | 100 | 0.98  |     0     | 0.00 0.00 0.00 | porcupine      |
| small_mammals            | squirrel    | 100 | 0.973 |     0.317 | 0.00 0.95 0.00 | rabbit         |
| non-insect_invertebrates | crab        | 100 | 0.937 |     0.297 | 0.00 0.89 0.00 | spider         |
| non-insect_invertebrates | worm        |  98 | 0.653 |     0.333 | 1.00 0.00 0.00 | snail          |

## ksub a1: hardest shared failures

| coarse_name              | fine_name   |   n |   ref |   matched | seeds          | partner_name   |
|:-------------------------|:------------|----:|------:|----------:|:---------------|:---------------|
| aquatic_mammals          | otter       |  98 | 0     |     0     | 0.00 0.00 0.00 | beaver         |
| aquatic_mammals          | seal        |  97 | 0     |     0     | 0.00 0.00 0.00 | beaver         |
| aquatic_mammals          | whale       |  99 | 0     |     0     | 0.00 0.00 0.00 | dolphin        |
| food_containers          | bowl        | 100 | 0     |     0     | 0.00 0.00 0.00 | plate          |
| food_containers          | can         | 100 | 0     |     0     | 0.00 0.00 0.00 | bottle         |
| trees                    | pine_tree   | 100 | 0     |     0     | 0.00 0.00 0.00 | maple_tree     |
| trees                    | oak_tree    | 100 | 0     |     0     | 0.00 0.00 0.00 | maple_tree     |
| small_mammals            | mouse       |  99 | 0     |     0     | 0.00 0.00 0.00 | hamster        |
| trees                    | willow_tree |  99 | 0     |     0     | 0.00 0.00 0.00 | maple_tree     |
| people                   | girl        |  99 | 0.286 |     0.269 | 0.00 0.81 0.00 | boy            |
| food_containers          | cup         | 100 | 0.28  |     0.277 | 0.83 0.00 0.00 | bowl           |
| small_mammals            | shrew       | 100 | 0.323 |     0.31  | 0.00 0.93 0.00 | hamster        |
| non-insect_invertebrates | lobster     | 100 | 0.227 |     0.333 | 0.00 0.00 1.00 | spider         |

## ksub a1: most frequent coarse confusions (kNN@20, share of the true class)

| true_name                    | pred_name                     |   rate |   rate_ref |
|:-----------------------------|:------------------------------|-------:|-----------:|
| large_natural_outdoor_scenes | trees                         | 0.0513 |     0.07   |
| medium_mammals               | small_mammals                 | 0.0234 |     0.0301 |
| large_natural_outdoor_scenes | large_man-made_outdoor_things | 0.0193 |     0.018  |
| reptiles                     | non-insect_invertebrates      | 0.0153 |     0.014  |
