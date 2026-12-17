# Second-encoder gate: dinov3_large + clip_l (breeds_entity30, fitted on train, scored on val)

**Uses K** (the true K_c). `true_*` and `group_*` read fine labels on train: diagnostics, not methods. Reference encoder: `dinov3_large`.
Provenance: git `eccce78bf27d48be041ba486b3459e607e74d57d-dirty`, config `configs/encoder_gate.yaml`, seeds [0, 1, 2]. **Conflicting images excluded from every split:** {'train': 1064, 'val': 125, 'test': 123} (conflicting images (same photo under different fine labels) are left out of every split).

Rules (docs/EXPERIMENT_SECOND_ENCODER.md; `concat` minus `dinov3_large`, 95% CI above 0): **pairs** (`group`) fails; **clusters** (`acc`) below the reference; **information** (`true`) fails.
Merged subclasses under `dinov3_large` k-means on train: 14.7 of 240 (mean over seeds), with 1868 of 30658 val images.

## Macro over coarse classes, seeds averaged (1000 resamples of the val images within coarse class; 95% CI)

| metric                                |   mean |     lo |     hi |
|:--------------------------------------|-------:|-------:|-------:|
| group_dinov3_large                    |  0.823 |  0.807 |  0.839 |
| group_clip_l                          |  0.787 |  0.769 |  0.806 |
| group_concat                          |  0.828 |  0.81  |  0.844 |
| acc_dinov3_large                      |  0.906 |  0.903 |  0.909 |
| acc_clip_l                            |  0.778 |  0.774 |  0.783 |
| acc_concat                            |  0.898 |  0.895 |  0.902 |
| true_dinov3_large                     |  0.942 |  0.939 |  0.944 |
| true_clip_l                           |  0.895 |  0.892 |  0.898 |
| true_concat                           |  0.943 |  0.94  |  0.945 |
| group_clip_l - dinov3_large           | -0.036 | -0.054 | -0.02  |
| group_concat - dinov3_large           |  0.004 | -0.006 |  0.015 |
| acc_clip_l - dinov3_large             | -0.128 | -0.132 | -0.123 |
| acc_concat - dinov3_large             | -0.008 | -0.01  | -0.005 |
| true_clip_l - dinov3_large            | -0.047 | -0.05  | -0.043 |
| true_concat - dinov3_large            |  0.001 | -0     |  0.003 |
| clip_l right where dinov3_large wrong |  0.33  |  0.311 |  0.35  |

## Per coarse class (mean over seeds)

|                                                                 |   acc_clip_l |   acc_concat |   acc_dinov3_large |   true_clip_l |   true_concat |   true_dinov3_large |
|:----------------------------------------------------------------|-------------:|-------------:|-------------------:|--------------:|--------------:|--------------------:|
| ('serpentes', 8)                                                |        0.666 |        0.836 |              0.84  |         0.771 |         0.884 |               0.888 |
| ('passerine, passeriform bird', 8)                              |        0.968 |        0.978 |              0.973 |         0.971 |         0.979 |               0.976 |
| ('saurian', 8)                                                  |        0.738 |        0.833 |              0.851 |         0.842 |         0.896 |               0.887 |
| ('arachnid, arachnoid', 8)                                      |        0.807 |        0.928 |              0.891 |         0.911 |         0.934 |               0.917 |
| ('aquatic bird', 8)                                             |        0.812 |        0.973 |              0.965 |         0.968 |         0.978 |               0.97  |
| ('crustacean', 8)                                               |        0.502 |        0.897 |              0.896 |         0.8   |         0.9   |               0.9   |
| ('carnivore', 8)                                                |        0.812 |        0.986 |              0.986 |         0.969 |         0.987 |               0.987 |
| ('insect', 8)                                                   |        0.96  |        0.982 |              0.968 |         0.962 |         0.983 |               0.978 |
| ('ungulate, hoofed mammal', 8)                                  |        0.85  |        0.984 |              0.984 |         0.94  |         0.984 |               0.986 |
| ('primate', 8)                                                  |        0.74  |        0.903 |              0.914 |         0.868 |         0.919 |               0.919 |
| ('bony fish', 8)                                                |        0.785 |        0.857 |              0.949 |         0.9   |         0.971 |               0.968 |
| ('barrier', 8)                                                  |        0.75  |        0.936 |              0.934 |         0.89  |         0.94  |               0.937 |
| ('building, edifice', 8)                                        |        0.96  |        0.959 |              0.81  |         0.963 |         0.963 |               0.954 |
| ('electronic equipment', 8)                                     |        0.893 |        0.927 |              0.933 |         0.928 |         0.945 |               0.942 |
| ('footwear, legwear', 8)                                        |        0.739 |        0.871 |              0.916 |         0.881 |         0.928 |               0.928 |
| ('garment', 8)                                                  |        0.759 |        0.908 |              0.925 |         0.905 |         0.958 |               0.96  |
| ('headdress, headgear', 8)                                      |        0.728 |        0.928 |              0.935 |         0.899 |         0.954 |               0.964 |
| ('home appliance, household appliance', 8)                      |        0.718 |        0.89  |              0.907 |         0.875 |         0.947 |               0.946 |
| ('kitchen utensil', 8)                                          |        0.731 |        0.782 |              0.906 |         0.871 |         0.932 |               0.934 |
| ('measuring instrument, measuring system, measuring device', 8) |        0.722 |        0.812 |              0.822 |         0.841 |         0.903 |               0.906 |
| ('motor vehicle, automotive vehicle', 8)                        |        0.849 |        0.871 |              0.838 |         0.95  |         0.964 |               0.92  |
| ('musical instrument, instrument', 8)                           |        0.721 |        0.952 |              0.959 |         0.896 |         0.958 |               0.96  |
| ('neckwear', 8)                                                 |        0.808 |        0.88  |              0.935 |         0.869 |         0.954 |               0.969 |
| ('sports equipment', 8)                                         |        0.786 |        0.822 |              0.854 |         0.92  |         0.95  |               0.956 |
| ('tableware', 8)                                                |        0.743 |        0.872 |              0.877 |         0.861 |         0.914 |               0.924 |
| ('tool', 8)                                                     |        0.73  |        0.944 |              0.915 |         0.894 |         0.952 |               0.961 |
| ('vessel, watercraft', 8)                                       |        0.842 |        0.841 |              0.848 |         0.888 |         0.911 |               0.906 |
| ('dish', 8)                                                     |        0.909 |        0.962 |              0.957 |         0.937 |         0.967 |               0.96  |
| ('vegetable, veggie, veg', 8)                                   |        0.564 |        0.794 |              0.855 |         0.796 |         0.924 |               0.933 |
| ('fruit', 8)                                                    |        0.76  |        0.847 |              0.836 |         0.879 |         0.915 |               0.911 |
