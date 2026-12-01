# Generation: dit_oracle (maskcon_new)

Provenance: git `7d92fbc1c469d912a2dccf431f61be9d34d0a418-dirty`, config `configs/gen_dit_oracle_maskcon_new.yaml`, seeds [0, 1, 2]. Conflicting images (same photo under different fine labels) are left out of every split: {'train': 98, 'val': 12, 'test': 101} (train / val / test). Scored on test.

## Mean and standard deviation over 3 seeds

| metric                   |      mean |       std |
|:-------------------------|----------:|----------:|
| G1 FID                   | 11.87     | 0.1294    |
| G1 KID                   |  0.006838 | 6.949e-05 |
| G1 recall                |  0.4144   | 0.003785  |
| G2 make acc              |  0.8467   | 0.006765  |
| G3 TV                    |  0.05582  | 0.002456  |
| G3 KL                    |  0.01302  | 0.0005898 |
| G4 covered               |  1        | 0         |
| G4 rare covered          |  1        | 0         |
| G5 excess KID            |  1.033    | 0.002842  |
| G5 coverage ratio        |  0.2742   | 0.008261  |
| G7 copies                |  0.1147   | 0.006395  |
| G7 copies, real          |  0.1297   | 0         |
| CAS coarse               |  0.8662   | 0.006608  |
| CAS subclass             |  0.7472   | 0.004497  |
| CAS subclass, real train |  0.8726   | 0         |
| G6 matched KID           |  1.085    | 0.004485  |
| G6 purity                |  0.8856   | 0.004347  |
| G6 unmatched real        |  0        | 0         |
| E1 fine acc (generated)  |  0.8137   | 0.007951  |
| E1 fine acc (real val)   |  0.8468   | 1.36e-16  |

## Per seed

|   seed |    step |   train_hours |   ddim_steps |   guidance |   n_labels |   G1 FID |   G1 KID |   G1 recall |   G2 make acc |   G3 TV |   G3 KL |   G4 covered |   G4 rare covered |   G5 excess KID |   G5 coverage ratio |   G7 copies |   G7 copies, real |   CAS coarse |   CAS subclass |   CAS subclass, real train |   G6 matched KID |   G6 purity |   G6 unmatched real |   E1 fine acc (generated) |   E1 fine acc (real val) |
|-------:|--------:|--------------:|-------------:|-----------:|-----------:|---------:|---------:|------------:|--------------:|--------:|--------:|-------------:|------------------:|----------------:|--------------------:|------------:|------------------:|-------------:|---------------:|---------------------------:|-----------------:|------------:|--------------------:|--------------------------:|-------------------------:|
|      0 | 7.5e+04 |         8.704 |           25 |        1.5 |        196 |    11.82 | 0.006828 |      0.4141 |        0.8474 | 0.0583  | 0.01321 |            1 |                 1 |           1.033 |              0.2748 |      0.1176 |            0.1297 |       0.863  |         0.7422 |                     0.8726 |            1.09  |      0.8836 |                   0 |                    0.812  |                   0.8468 |
|      1 | 7.5e+04 |         8.74  |           25 |        1.5 |        196 |    12.01 | 0.006912 |      0.4183 |        0.8396 | 0.05578 | 0.0135  |            1 |                 1 |           1.031 |              0.2656 |      0.1074 |            0.1297 |       0.8617 |         0.7488 |                     0.8726 |            1.082 |      0.8827 |                   0 |                    0.8067 |                   0.8468 |
|      2 | 7.5e+04 |         8.789 |           25 |        1.5 |        196 |    11.76 | 0.006774 |      0.4107 |        0.8531 | 0.05339 | 0.01237 |            1 |                 1 |           1.037 |              0.2821 |      0.1191 |            0.1297 |       0.8738 |         0.7508 |                     0.8726 |            1.082 |      0.8906 |                   0 |                    0.8224 |                   0.8468 |

Figures (seed 0): [samples.png](dit_oracle_s0_step075000_ddim25_A/samples.png), [nearest_real.png](dit_oracle_s0_step075000_ddim25_A/nearest_real.png), [embedding.png](dit_oracle_s0_step075000_ddim25_A/embedding.png), [g7_nn_grid.png](dit_oracle_s0_step075000_ddim25_A/g7_nn_grid.png)
