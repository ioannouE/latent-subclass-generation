# ksub failures on test: breeds_entity30

Written at git `5a6d79667ad46f778c7b5b7995c9cb116a996271-dirty` from `configs/ksub_failures_breeds_entity30.yaml`; seeds [0, 1, 2]. **1312 conflicting images ({'train': 1064, 'val': 125, 'test': 123})
are excluded from every split.** Runs (cluster file stem / feature stem): `DINOv3-L known K` = ksub_frozen_large / dinov3_large; `DINOv3-L unknown K` = ksub_frozen_large_khat / dinov3_large; `ksub known K` = ksub_cifar_best_large / ksub_cifar_best_large_s{seed}; `ksub a2f` = ksub_a2f_large_khat / ksub_a2f_large_khat_s{seed}; `ksub a1` = ksub_a1_large_khat / ksub_a1_large_khat_s{seed}. Known K: cifar_best (the val choice). Unknown K (estimator stability, the val choice): a2f (2 x K-hat training, frozen K-hat readout) and a1 (K-hat training, K-hat re-estimated on trained z). References: frozen DINOv3-L k-means with K_c and with the same K-hat. All runs were fixed before this analysis; nothing is chosen here.

Matched share = share of a subclass's test images in its Hungarian-matched own cluster; failed = < 0.5. Category against
`DINOv3-L known K`: run only = the run fails and the reference does not; shared = both fail; fixed = only the reference fails.
Partner = the other subclass with most images in the subclass's largest own cluster (seed 0). kNN coarse = kNN@20 on train.

## ACC own per coarse class (mean over seeds)

| coarse_name                                              |   DINOv3-L known K |   DINOv3-L unknown K |   ksub known K |   ksub a2f |   ksub a1 |
|:---------------------------------------------------------|-------------------:|---------------------:|---------------:|-----------:|----------:|
| aquatic bird                                             |              0.967 |                0.967 |          0.965 |      0.912 |     0.499 |
| arachnid, arachnoid                                      |              0.877 |                0.865 |          0.878 |      0.907 |     0.655 |
| barrier                                                  |              0.957 |                0.925 |          0.955 |      0.925 |     0.492 |
| bony fish                                                |              0.965 |                0.708 |          0.962 |      0.701 |     0.721 |
| building, edifice                                        |              0.797 |                0.764 |          0.812 |      0.767 |     0.805 |
| carnivore                                                |              0.982 |                0.982 |          0.985 |      0.986 |     0.823 |
| crustacean                                               |              0.895 |                0.684 |          0.879 |      0.715 |     0.698 |
| dish                                                     |              0.957 |                0.957 |          0.951 |      0.94  |     0.645 |
| electronic equipment                                     |              0.947 |                0.947 |          0.951 |      0.952 |     0.649 |
| footwear, legwear                                        |              0.912 |                0.912 |          0.911 |      0.839 |     0.629 |
| fruit                                                    |              0.831 |                0.894 |          0.859 |      0.842 |     0.898 |
| garment                                                  |              0.955 |                0.955 |          0.947 |      0.941 |     0.794 |
| headdress, headgear                                      |              0.854 |                0.846 |          0.856 |      0.826 |     0.497 |
| home appliance, household appliance                      |              0.917 |                0.876 |          0.913 |      0.897 |     0.763 |
| insect                                                   |              0.955 |                0.955 |          0.948 |      0.947 |     0.648 |
| kitchen utensil                                          |              0.874 |                0.792 |          0.877 |      0.806 |     0.664 |
| measuring instrument, measuring system, measuring device |              0.848 |                0.848 |          0.87  |      0.854 |     0.498 |
| motor vehicle, automotive vehicle                        |              0.845 |                0.825 |          0.852 |      0.835 |     0.586 |
| musical instrument, instrument                           |              0.936 |                0.936 |          0.938 |      0.919 |     0.648 |
| neckwear                                                 |              0.94  |                0.932 |          0.928 |      0.922 |     0.787 |
| passerine, passeriform bird                              |              0.962 |                0.962 |          0.969 |      0.964 |     0.498 |
| primate                                                  |              0.931 |                0.931 |          0.941 |      0.941 |     0.573 |
| saurian                                                  |              0.808 |                0.808 |          0.845 |      0.846 |     0.815 |
| serpentes                                                |              0.864 |                0.661 |          0.895 |      0.635 |     0.536 |
| sports equipment                                         |              0.882 |                0.879 |          0.903 |      0.86  |     0.861 |
| tableware                                                |              0.861 |                0.812 |          0.893 |      0.832 |     0.75  |
| tool                                                     |              0.907 |                0.86  |          0.909 |      0.87  |     0.62  |
| ungulate, hoofed mammal                                  |              0.985 |                0.985 |          0.987 |      0.987 |     0.662 |
| vegetable, veggie, veg                                   |              0.834 |                0.338 |          0.839 |      0.353 |     0.414 |
| vessel, watercraft                                       |              0.827 |                0.626 |          0.838 |      0.61  |     0.642 |

## Own clusters K per coarse class (mean over seeds; all splits)

| coarse_name                                              |   K_c |   DINOv3-L known K |   DINOv3-L unknown K |   ksub known K |   ksub a2f |   ksub a1 |
|:---------------------------------------------------------|------:|-------------------:|---------------------:|---------------:|-----------:|----------:|
| aquatic bird                                             |     8 |                  8 |                  8   |              8 |        8   |       4   |
| arachnid, arachnoid                                      |     8 |                  8 |                  8.3 |              8 |        8.3 |       5.7 |
| barrier                                                  |     8 |                  8 |                  8.7 |              8 |        8.7 |       4   |
| bony fish                                                |     8 |                  8 |                  6.7 |              8 |        6.7 |       6.3 |
| building, edifice                                        |     8 |                  8 |                  7.3 |              8 |        7.3 |       6.7 |
| carnivore                                                |     8 |                  8 |                  8   |              8 |        8   |       6.7 |
| crustacean                                               |     8 |                  8 |                  6   |              8 |        6   |       6   |
| dish                                                     |     8 |                  8 |                  8   |              8 |        8   |       5.3 |
| electronic equipment                                     |     8 |                  8 |                  8   |              8 |        8   |       5.3 |
| footwear, legwear                                        |     8 |                  8 |                  8   |              8 |        8   |       5.3 |
| fruit                                                    |     8 |                  8 |                  7   |              8 |        7   |       7   |
| garment                                                  |     8 |                  8 |                  8   |              8 |        8   |       6.7 |
| headdress, headgear                                      |     8 |                  8 |                  8.7 |              8 |        8.7 |       4   |
| home appliance, household appliance                      |     8 |                  8 |                  8.7 |              8 |        8.7 |       7   |
| insect                                                   |     8 |                  8 |                  8   |              8 |        8   |       5.3 |
| kitchen utensil                                          |     8 |                  8 |                  9.3 |              8 |        9.3 |       6   |
| measuring instrument, measuring system, measuring device |     8 |                  8 |                  8   |              8 |        8   |       4   |
| motor vehicle, automotive vehicle                        |     8 |                  8 |                  7.7 |              8 |        7.7 |       5   |
| musical instrument, instrument                           |     8 |                  8 |                  8   |              8 |        8   |       5.3 |
| neckwear                                                 |     8 |                  8 |                  8.3 |              8 |        8.3 |       6.7 |
| passerine, passeriform bird                              |     8 |                  8 |                  8   |              8 |        8   |       4   |
| primate                                                  |     8 |                  8 |                  8   |              8 |        8   |       4.7 |
| saurian                                                  |     8 |                  8 |                  8   |              8 |        8   |       7.3 |
| serpentes                                                |     8 |                  8 |                  6   |              8 |        6   |       4.7 |
| sports equipment                                         |     8 |                  8 |                  9   |              8 |        9   |       8   |
| tableware                                                |     8 |                  8 |                  7   |              8 |        7   |       6.3 |
| tool                                                     |     8 |                  8 |                  9   |              8 |        9   |       5   |
| ungulate, hoofed mammal                                  |     8 |                  8 |                  8   |              8 |        8   |       5.3 |
| vegetable, veggie, veg                                   |     8 |                  8 |                  8   |              8 |        8   |       4.3 |
| vessel, watercraft                                       |     8 |                  8 |                  6.3 |              8 |        6.3 |       6   |

## Subclasses per category

| run                |   fixed |   ok |   run only |   shared |
|:-------------------|--------:|-----:|-----------:|---------:|
| DINOv3-L known K   |       0 |  233 |          0 |        7 |
| DINOv3-L unknown K |       0 |  220 |         13 |        7 |
| ksub known K       |       4 |  232 |          1 |        3 |
| ksub a2f           |       1 |  221 |         12 |        6 |
| ksub a1            |       1 |  161 |         72 |        6 |

## ksub known K: largest losses against DINOv3-L known K

| coarse_name   | fine_name   |   n |   ref |   matched | seeds          | partner_name          |
|:--------------|:------------|----:|------:|----------:|:---------------|:----------------------|
| fruit         | corn        |  47 | 0.851 |     0.383 | 0.36 0.43 0.36 | ear, spike, capitulum |

## ksub known K: hardest shared failures

| coarse_name         | fine_name   |   n |   ref |   matched | seeds          | partner_name           |
|:--------------------|:------------|----:|------:|----------:|:---------------|:-----------------------|
| headdress, headgear | pickelhaube |  49 | 0.061 |     0.061 | 0.06 0.06 0.06 | bearskin, busby, shako |
| building, edifice   | palace      |  49 | 0     |     0.068 | 0.06 0.06 0.08 | castle                 |
| vessel, watercraft  | catamaran   |  50 | 0.22  |     0.273 | 0.26 0.28 0.28 | trimaran               |

## ksub known K: most frequent coarse confusions (kNN@20, share of the true class)

| true_name       | pred_name                           |   rate |   rate_ref |
|:----------------|:------------------------------------|-------:|-----------:|
| kitchen utensil | tableware                           | 0.0378 |     0.0327 |
| kitchen utensil | home appliance, household appliance | 0.0311 |     0.0252 |
| tableware       | kitchen utensil                     | 0.0275 |     0.0375 |
| kitchen utensil | dish                                | 0.0252 |     0.0227 |
