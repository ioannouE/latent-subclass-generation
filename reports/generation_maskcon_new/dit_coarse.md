# Generation: dit_coarse (maskcon_new)

Provenance: git `7d92fbc1c469d912a2dccf431f61be9d34d0a418-dirty`, config `configs/gen_dit_coarse_maskcon_new.yaml`, seeds [0, 1, 2]. Conflicting images (same photo under different fine labels) are left out of every split: {'train': 98, 'val': 12, 'test': 101} (train / val / test). Scored on test.

## Mean and standard deviation over 3 seeds

| metric                   |      mean |       std |
|:-------------------------|----------:|----------:|
| G1 FID                   | 11.09     | 0.1143    |
| G1 KID                   |  0.006274 | 9.736e-05 |
| G1 recall                |  0.4502   | 0.01108   |
| G2 make acc              |  0.8026   | 0.005366  |
| G3 TV                    |  0.2527   | 0.001591  |
| G3 KL                    |  0.2373   | 0.01489   |
| G4 covered               |  0.7802   | 0.0411    |
| G4 rare covered          |  0.7209   | 0.05759   |
| G5 excess KID            |  1.465    | 0.03676   |
| G5 coverage ratio        |  0.1055   | 0.005918  |
| G7 copies                |  0.03783  | 0.004072  |
| G7 copies, real          |  0.1297   | 0         |
| CAS coarse               |  0.8068   | 0.00205   |
| CAS subclass             |  0.06651  | 0.0006967 |
| CAS subclass, real train |  0.8726   | 0         |

## Per seed

|   seed |    step |   train_hours |   ddim_steps |   guidance |   n_labels |   G1 FID |   G1 KID |   G1 recall |   G2 make acc |   G3 TV |   G3 KL |   G4 covered |   G4 rare covered |   G5 excess KID |   G5 coverage ratio |   G7 copies |   G7 copies, real |   CAS coarse |   CAS subclass |   CAS subclass, real train |
|-------:|--------:|--------------:|-------------:|-----------:|-----------:|---------:|---------:|------------:|--------------:|--------:|--------:|-------------:|------------------:|----------------:|--------------------:|------------:|------------------:|-------------:|---------------:|---------------------------:|
|      0 | 7.5e+04 |         8.731 |           25 |        1.5 |          8 |    10.96 | 0.006164 |      0.4626 |        0.8026 |  0.2526 |  0.2279 |       0.7833 |            0.7872 |           1.44  |             0.1107  |      0.035  |            0.1297 |       0.8057 |        0.06571 |                     0.8726 |
|      1 | 7.5e+04 |         8.773 |           25 |        1.5 |          8 |    11.18 | 0.006348 |      0.4466 |        0.8079 |  0.2544 |  0.2544 |       0.7376 |            0.6919 |           1.448 |             0.1066  |      0.0425 |            0.1297 |       0.8092 |        0.067   |                     0.8726 |
|      2 | 7.5e+04 |         8.771 |           25 |        1.5 |          8 |    11.14 | 0.006311 |      0.4413 |        0.7972 |  0.2512 |  0.2294 |       0.8196 |            0.6836 |           1.507 |             0.09905 |      0.036  |            0.1297 |       0.8056 |        0.06681 |                     0.8726 |

Figures (seed 0): [samples.png](dit_coarse_s0_step075000_ddim25_A/samples.png), [nearest_real.png](dit_coarse_s0_step075000_ddim25_A/nearest_real.png), [embedding.png](dit_coarse_s0_step075000_ddim25_A/embedding.png), [g7_nn_grid.png](dit_coarse_s0_step075000_ddim25_A/g7_nn_grid.png)
