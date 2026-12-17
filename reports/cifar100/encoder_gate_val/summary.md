# Second-encoder gate: dinov3_large + clip_l (cifar100, fitted on train, scored on val)

**Uses K** (the true K_c). `true_*` and `group_*` read fine labels on train: diagnostics, not methods. Reference encoder: `dinov3_large`.
Provenance: git `eccce78bf27d48be041ba486b3459e607e74d57d-dirty`, config `configs/encoder_gate.yaml`, seeds [0, 1, 2]. **Conflicting images excluded from every split:** {'train': 68, 'val': 5, 'test': 17} (conflicting images (same photo under different fine labels) are left out of every split).

Rules (docs/EXPERIMENT_SECOND_ENCODER.md; `concat` minus `dinov3_large`, 95% CI above 0): **pairs** (`group`) fails; **clusters** (`acc`) below the reference; **information** (`true`) fails.
Merged subclasses under `dinov3_large` k-means on train: 4.0 of 100 (mean over seeds), with 199 of 4995 val images.

## Macro over coarse classes, seeds averaged (1000 resamples of the val images within coarse class; 95% CI)

| metric                                |   mean |     lo |     hi |
|:--------------------------------------|-------:|-------:|-------:|
| group_dinov3_large                    |  0.864 |  0.818 |  0.908 |
| group_clip_l                          |  0.809 |  0.752 |  0.862 |
| group_concat                          |  0.854 |  0.804 |  0.903 |
| acc_dinov3_large                      |  0.907 |  0.899 |  0.914 |
| acc_clip_l                            |  0.548 |  0.535 |  0.56  |
| acc_concat                            |  0.871 |  0.863 |  0.88  |
| true_dinov3_large                     |  0.943 |  0.937 |  0.949 |
| true_clip_l                           |  0.832 |  0.821 |  0.842 |
| true_concat                           |  0.939 |  0.932 |  0.945 |
| group_clip_l - dinov3_large           | -0.055 | -0.106 | -0.008 |
| group_concat - dinov3_large           | -0.01  | -0.046 |  0.027 |
| acc_clip_l - dinov3_large             | -0.359 | -0.373 | -0.345 |
| acc_concat - dinov3_large             | -0.035 | -0.044 | -0.027 |
| true_clip_l - dinov3_large            | -0.112 | -0.122 | -0.101 |
| true_concat - dinov3_large            | -0.005 | -0.01  |  0     |
| clip_l right where dinov3_large wrong |  0.33  |  0.275 |  0.386 |

## Per coarse class (mean over seeds)

|                                       |   acc_clip_l |   acc_concat |   acc_dinov3_large |   true_clip_l |   true_concat |   true_dinov3_large |
|:--------------------------------------|-------------:|-------------:|-------------------:|--------------:|--------------:|--------------------:|
| ('aquatic_mammals', 5)                |        0.445 |        0.71  |              0.802 |         0.704 |         0.923 |               0.911 |
| ('fish', 5)                           |        0.552 |        0.88  |              0.92  |         0.704 |         0.92  |               0.928 |
| ('flowers', 5)                        |        0.353 |        0.952 |              0.96  |         0.84  |         0.972 |               0.964 |
| ('food_containers', 5)                |        0.487 |        0.812 |              0.904 |         0.812 |         0.916 |               0.924 |
| ('fruit_and_vegetables', 5)           |        0.604 |        0.96  |              0.976 |         0.904 |         0.96  |               0.976 |
| ('household_electrical_devices', 5)   |        0.591 |        0.92  |              0.916 |         0.872 |         0.948 |               0.98  |
| ('household_furniture', 5)            |        0.467 |        0.892 |              0.919 |         0.824 |         0.928 |               0.94  |
| ('insects', 5)                        |        0.493 |        0.919 |              0.912 |         0.828 |         0.94  |               0.952 |
| ('large_carnivores', 5)               |        0.484 |        0.976 |              0.952 |         0.888 |         0.992 |               0.972 |
| ('large_man-made_outdoor_things', 5)  |        0.681 |        0.961 |              0.933 |         0.928 |         0.968 |               0.96  |
| ('large_natural_outdoor_scenes', 5)   |        0.62  |        0.872 |              0.888 |         0.848 |         0.92  |               0.92  |
| ('large_omnivores_and_herbivores', 5) |        0.705 |        0.992 |              1     |         0.912 |         0.996 |               1     |
| ('medium_mammals', 5)                 |        0.597 |        0.896 |              0.972 |         0.8   |         0.956 |               0.972 |
| ('non-insect_invertebrates', 5)       |        0.571 |        0.797 |              0.964 |         0.784 |         0.964 |               0.968 |
| ('people', 5)                         |        0.396 |        0.585 |              0.668 |         0.835 |         0.871 |               0.835 |
| ('reptiles', 5)                       |        0.503 |        0.92  |              0.968 |         0.86  |         0.948 |               0.972 |
| ('small_mammals', 5)                  |        0.443 |        0.784 |              0.792 |         0.732 |         0.884 |               0.912 |
| ('trees', 5)                          |        0.465 |        0.657 |              0.742 |         0.711 |         0.803 |               0.811 |
| ('vehicles_1', 5)                     |        0.768 |        0.992 |              0.992 |         0.952 |         0.992 |               0.992 |
| ('vehicles_2', 5)                     |        0.732 |        0.952 |              0.96  |         0.896 |         0.972 |               0.976 |
