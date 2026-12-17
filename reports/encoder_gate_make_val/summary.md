# Second-encoder gate: dinov3_large + clip_l (make, fitted on train, scored on val)

**Uses K** (the true K_c). `true_*` and `group_*` read fine labels on train: diagnostics, not methods. Reference encoder: `dinov3_large`.
Provenance: git `eccce78bf27d48be041ba486b3459e607e74d57d-dirty`, config `configs/encoder_gate.yaml`, seeds [0, 1, 2]. **Conflicting images excluded from every split:** {'train': 59, 'val': 8, 'test': 87} (conflicting images (same photo under different fine labels) are left out of every split).

Rules (docs/EXPERIMENT_SECOND_ENCODER.md; `concat` minus `dinov3_large`, 95% CI above 0): **pairs** (`group`) fails; **clusters** (`acc`) fails; **information** (`true`) fails.
Merged subclasses under `dinov3_large` k-means on train: 60.3 of 170 (mean over seeds), with 242 of 726 val images.

## Macro over coarse classes, seeds averaged (1000 resamples of the val images within coarse class; 95% CI)

| metric                                |   mean |     lo |     hi |
|:--------------------------------------|-------:|-------:|-------:|
| group_dinov3_large                    |  0.898 |  0.855 |  0.935 |
| group_clip_l                          |  0.87  |  0.821 |  0.911 |
| group_concat                          |  0.91  |  0.871 |  0.945 |
| acc_dinov3_large                      |  0.801 |  0.768 |  0.833 |
| acc_clip_l                            |  0.73  |  0.701 |  0.759 |
| acc_concat                            |  0.801 |  0.768 |  0.83  |
| true_dinov3_large                     |  0.919 |  0.894 |  0.942 |
| true_clip_l                           |  0.901 |  0.875 |  0.926 |
| true_concat                           |  0.926 |  0.899 |  0.95  |
| group_clip_l - dinov3_large           | -0.028 | -0.078 |  0.017 |
| group_concat - dinov3_large           |  0.012 | -0.013 |  0.038 |
| acc_clip_l - dinov3_large             | -0.071 | -0.107 | -0.032 |
| acc_concat - dinov3_large             | -0     | -0.018 |  0.019 |
| true_clip_l - dinov3_large            | -0.018 | -0.044 |  0.008 |
| true_concat - dinov3_large            |  0.007 | -0.007 |  0.021 |
| clip_l right where dinov3_large wrong |  0.52  |  0.456 |  0.581 |

## Per coarse class (mean over seeds)

|                      |   acc_clip_l |   acc_concat |   acc_dinov3_large |   true_clip_l |   true_concat |   true_dinov3_large |
|:---------------------|-------------:|-------------:|-------------------:|--------------:|--------------:|--------------------:|
| ('Acura', 6)         |        0.71  |        0.957 |              0.928 |         0.87  |         0.957 |               0.957 |
| ('Aston Martin', 4)  |        0.354 |        0.438 |              0.438 |         0.688 |         0.562 |               0.5   |
| ('Audi', 13)         |        0.548 |        0.637 |              0.589 |         0.714 |         0.893 |               0.857 |
| ('BMW', 13)          |        0.481 |        0.667 |              0.66  |         0.904 |         0.923 |               0.865 |
| ('Bentley', 5)       |        0.731 |        0.756 |              0.782 |         0.962 |         0.923 |               0.885 |
| ('Bugatti', 2)       |        0.6   |        0.6   |              0.6   |         0.8   |         0.8   |               0.8   |
| ('Buick', 4)         |        0.812 |        0.938 |              0.938 |         0.938 |         0.938 |               0.938 |
| ('Cadillac', 3)      |        1     |        1     |              1     |         1     |         1     |               1     |
| ('Chevrolet', 22)    |        0.524 |        0.67  |              0.659 |         0.692 |         0.802 |               0.758 |
| ('Chrysler', 6)      |        0.923 |        1     |              1     |         1     |         1     |               1     |
| ('Dodge', 13)        |        0.656 |        0.754 |              0.754 |         0.885 |         0.967 |               0.951 |
| ('FIAT', 2)          |        1     |        0.667 |              0.667 |         1     |         0.833 |               0.833 |
| ('Ferrari', 4)       |        0.5   |        0.75  |              0.75  |         0.938 |         0.938 |               0.875 |
| ('Ford', 11)         |        0.849 |        0.956 |              1     |         0.906 |         0.981 |               1     |
| ('GMC', 5)           |        0.653 |        1     |              1     |         1     |         1     |               1     |
| ('HUMMER', 2)        |        1     |        1     |              0.875 |         1     |         1     |               1     |
| ('Honda', 3)         |        0.875 |        0.5   |              0.5   |         0.938 |         1     |               1     |
| ('Hyundai', 11)      |        0.611 |        0.873 |              0.857 |         0.929 |         0.976 |               0.976 |
| ('Infiniti', 2)      |        1     |        1     |              1     |         1     |         1     |               1     |
| ('Jeep', 5)          |        0.606 |        0.818 |              0.818 |         0.773 |         1     |               1     |
| ('Lamborghini', 4)   |        0.824 |        0.804 |              0.706 |         0.941 |         1     |               1     |
| ('Land Rover', 2)    |        0.875 |        0.875 |              1     |         0.875 |         0.875 |               1     |
| ('Mercedes-Benz', 6) |        0.667 |        0.798 |              0.786 |         0.929 |         0.929 |               0.893 |
| ('Nissan', 4)        |        1     |        1     |              1     |         1     |         1     |               1     |
| ('Rolls-Royce', 3)   |        0.567 |        0.4   |              0.5   |         0.8   |         0.7   |               0.7   |
| ('Spyker', 2)        |        0.593 |        0.778 |              0.778 |         0.667 |         0.778 |               0.778 |
| ('Suzuki', 4)        |        0.569 |        0.765 |              0.765 |         0.882 |         1     |               1     |
| ('Toyota', 4)        |        0.688 |        0.938 |              1     |         1     |         1     |               1     |
| ('Volkswagen', 2)    |        0.692 |        0.692 |              0.692 |         1     |         1     |               1     |
| ('Volvo', 3)         |        1     |        1     |              1     |         1     |         1     |               1     |
