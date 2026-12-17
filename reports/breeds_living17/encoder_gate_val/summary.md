# Second-encoder gate: dinov3_large + clip_l (breeds_living17, fitted on train, scored on val)

**Uses K** (the true K_c). `true_*` and `group_*` read fine labels on train: diagnostics, not methods. Reference encoder: `dinov3_large`.
Provenance: git `eccce78bf27d48be041ba486b3459e607e74d57d-dirty`, config `configs/encoder_gate.yaml`, seeds [0, 1, 2]. **Conflicting images excluded from every split:** {'train': 1032, 'val': 106, 'test': 77} (conflicting images (same photo under different fine labels) are left out of every split).

Rules (docs/EXPERIMENT_SECOND_ENCODER.md; `concat` minus `dinov3_large`, 95% CI above 0): **pairs** (`group`) fails; **clusters** (`acc`) passes; **information** (`true`) fails.
Merged subclasses under `dinov3_large` k-means on train: 6.0 of 68 (mean over seeds), with 772 of 8734 val images.

## Macro over coarse classes, seeds averaged (1000 resamples of the val images within coarse class; 95% CI)

| metric                                |   mean |     lo |     hi |
|:--------------------------------------|-------:|-------:|-------:|
| group_dinov3_large                    |  0.893 |  0.872 |  0.914 |
| group_clip_l                          |  0.845 |  0.821 |  0.87  |
| group_concat                          |  0.903 |  0.882 |  0.924 |
| acc_dinov3_large                      |  0.87  |  0.863 |  0.878 |
| acc_clip_l                            |  0.802 |  0.794 |  0.81  |
| acc_concat                            |  0.89  |  0.883 |  0.897 |
| true_dinov3_large                     |  0.914 |  0.908 |  0.92  |
| true_clip_l                           |  0.871 |  0.864 |  0.878 |
| true_concat                           |  0.915 |  0.909 |  0.921 |
| group_clip_l - dinov3_large           | -0.047 | -0.071 | -0.022 |
| group_concat - dinov3_large           |  0.01  | -0.003 |  0.024 |
| acc_clip_l - dinov3_large             | -0.068 | -0.076 | -0.061 |
| acc_concat - dinov3_large             |  0.02  |  0.016 |  0.024 |
| true_clip_l - dinov3_large            | -0.043 | -0.048 | -0.037 |
| true_concat - dinov3_large            |  0.001 | -0.002 |  0.004 |
| clip_l right where dinov3_large wrong |  0.305 |  0.267 |  0.342 |

## Per coarse class (mean over seeds)

|                                                               |   acc_clip_l |   acc_concat |   acc_dinov3_large |   true_clip_l |   true_concat |   true_dinov3_large |
|:--------------------------------------------------------------|-------------:|-------------:|-------------------:|--------------:|--------------:|--------------------:|
| ('salamander', 4)                                             |        0.872 |        0.92  |              0.907 |         0.891 |         0.928 |               0.918 |
| ('turtle', 4)                                                 |        0.776 |        0.862 |              0.863 |         0.828 |         0.874 |               0.882 |
| ('lizard', 4)                                                 |        0.864 |        0.948 |              0.948 |         0.902 |         0.956 |               0.956 |
| ('snake, serpent, ophidian', 4)                               |        0.846 |        0.911 |              0.859 |         0.873 |         0.932 |               0.929 |
| ('spider', 4)                                                 |        0.812 |        0.837 |              0.849 |         0.825 |         0.861 |               0.867 |
| ('grouse', 4)                                                 |        0.753 |        0.896 |              0.902 |         0.863 |         0.908 |               0.908 |
| ('parrot', 4)                                                 |        0.963 |        0.99  |              0.985 |         0.965 |         0.992 |               0.985 |
| ('crab', 4)                                                   |        0.519 |        0.863 |              0.871 |         0.804 |         0.876 |               0.873 |
| ('dog, domestic dog, Canis familiaris', 4)                    |        0.946 |        0.983 |              0.979 |         0.969 |         0.985 |               0.981 |
| ('wolf', 4)                                                   |        0.744 |        0.888 |              0.898 |         0.872 |         0.894 |               0.9   |
| ('fox', 4)                                                    |        0.667 |        0.807 |              0.807 |         0.779 |         0.825 |               0.811 |
| ('domestic cat, house cat, Felis domesticus, Felis catus', 4) |        0.779 |        0.794 |              0.785 |         0.863 |         0.89  |               0.881 |
| ('bear', 4)                                                   |        0.912 |        0.958 |              0.956 |         0.937 |         0.965 |               0.962 |
| ('beetle', 4)                                                 |        0.776 |        0.869 |              0.871 |         0.829 |         0.898 |               0.911 |
| ('butterfly', 4)                                              |        0.958 |        0.973 |              0.619 |         0.963 |         0.975 |               0.967 |
| ('ape', 4)                                                    |        0.954 |        0.971 |              0.973 |         0.958 |         0.971 |               0.973 |
| ('monkey', 4)                                                 |        0.494 |        0.662 |              0.724 |         0.691 |         0.823 |               0.841 |
