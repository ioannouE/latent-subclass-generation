# Second-encoder gate: dinov3_large + clip_l (maskcon_new, fitted on train, scored on val)

**Uses K** (the true K_c). `true_*` and `group_*` read fine labels on train: diagnostics, not methods. Reference encoder: `dinov3_large`.
Provenance: git `eccce78bf27d48be041ba486b3459e607e74d57d-dirty`, config `configs/encoder_gate.yaml`, seeds [0, 1, 2]. **Conflicting images excluded from every split:** {'train': 98, 'val': 12, 'test': 101} (conflicting images (same photo under different fine labels) are left out of every split).

Rules (docs/EXPERIMENT_SECOND_ENCODER.md; `concat` minus `dinov3_large`, 95% CI above 0): **pairs** (`group`) fails; **clusters** (`acc`) fails; **information** (`true`) fails.
Merged subclasses under `dinov3_large` k-means on train: 58.7 of 196 (mean over seeds), with 234 of 803 val images.

## Macro over coarse classes, seeds averaged (1000 resamples of the val images within coarse class; 95% CI)

| metric                                |   mean |     lo |     hi |
|:--------------------------------------|-------:|-------:|-------:|
| group_dinov3_large                    |  0.8   |  0.731 |  0.866 |
| group_clip_l                          |  0.785 |  0.711 |  0.846 |
| group_concat                          |  0.808 |  0.733 |  0.874 |
| acc_dinov3_large                      |  0.818 |  0.791 |  0.843 |
| acc_clip_l                            |  0.698 |  0.673 |  0.727 |
| acc_concat                            |  0.822 |  0.797 |  0.847 |
| true_dinov3_large                     |  0.91  |  0.883 |  0.933 |
| true_clip_l                           |  0.87  |  0.842 |  0.898 |
| true_concat                           |  0.918 |  0.895 |  0.942 |
| group_clip_l - dinov3_large           | -0.015 | -0.096 |  0.071 |
| group_concat - dinov3_large           |  0.008 | -0.051 |  0.072 |
| acc_clip_l - dinov3_large             | -0.119 | -0.149 | -0.09  |
| acc_concat - dinov3_large             |  0.005 | -0.011 |  0.021 |
| true_clip_l - dinov3_large            | -0.039 | -0.067 | -0.01  |
| true_concat - dinov3_large            |  0.008 | -0.009 |  0.028 |
| clip_l right where dinov3_large wrong |  0.548 |  0.456 |  0.598 |

## Per coarse class (mean over seeds)

|                     |   acc_clip_l |   acc_concat |   acc_dinov3_large |   true_clip_l |   true_concat |   true_dinov3_large |
|:--------------------|-------------:|-------------:|-------------------:|--------------:|--------------:|--------------------:|
| ('Cab', 18)         |        0.484 |        0.711 |              0.716 |         0.613 |         0.853 |               0.813 |
| ('Sedan', 50)       |        0.631 |        0.75  |              0.766 |         0.868 |         0.941 |               0.946 |
| ('SUV', 36)         |        0.595 |        0.832 |              0.872 |         0.859 |         0.96  |               0.973 |
| ('Convertible', 30) |        0.753 |        0.824 |              0.797 |         0.935 |         0.919 |               0.854 |
| ('Coupe', 29)       |        0.803 |        0.852 |              0.789 |         0.974 |         0.966 |               0.966 |
| ('Hatchback', 14)   |        0.918 |        1     |              0.971 |         0.982 |         1     |               1     |
| ('Wagon', 6)        |        0.861 |        0.861 |              0.875 |         0.917 |         0.875 |               0.875 |
| ('Van', 13)         |        0.541 |        0.748 |              0.755 |         0.811 |         0.83  |               0.849 |
