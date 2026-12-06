# Generation: dit_cluster_dinov3_large_khat (maskcon_new)

Provenance: git `be67263f63f1e07c41f00580da26e826aee32598-dirty`, config `configs/gen_dit_cluster_dinov3_large_khat_maskcon_new.yaml`, seeds [0, 1, 2]. Conflicting images (same photo under different fine labels) are left out of every split: {'train': 98, 'val': 12, 'test': 101} (train / val / test). Scored on test.

## Mean and standard deviation over 3 seeds

| metric                   |      mean |      std |
|:-------------------------|----------:|---------:|
| G1 FID                   | 11.73     | 0.1603   |
| G1 KID                   |  0.006797 | 0.000167 |
| G1 recall                |  0.4178   | 0.006502 |
| G2 make acc              |  0.8524   | 0.007525 |
| G3 TV                    |  0.09619  | 0.01219  |
| G3 KL                    |  0.04341  | 0.01263  |
| G4 covered               |  0.9897   | 0.008226 |
| G4 rare covered          |  0.9896   | 0.004511 |
| G5 excess KID            |  1.028    | 0.03449  |
| G5 coverage ratio        |  0.2719   | 0.01776  |
| G7 copies                |  0.1087   | 0.01071  |
| G7 copies, real          |  0.1297   | 0        |
| CAS coarse               |  0.8667   | 0.01004  |
| CAS subclass             |  0.6179   | 0.02687  |
| CAS subclass, real train |  0.8726   | 0        |
| G6 matched KID           |  1.129    | 0.03756  |
| G6 purity                |  0.7745   | 0.03204  |
| G6 unmatched real        |  2.417    | 0.5907   |

## Per seed

|   seed |    step |   train_hours |   ddim_steps |   guidance |   n_labels |   G1 FID |   G1 KID |   G1 recall |   G2 make acc |   G3 TV |   G3 KL |   G4 covered |   G4 rare covered |   G5 excess KID |   G5 coverage ratio |   G7 copies |   G7 copies, real |   CAS coarse |   CAS subclass |   CAS subclass, real train |   G6 matched KID |   G6 purity |   G6 unmatched real |
|-------:|--------:|--------------:|-------------:|-----------:|-----------:|---------:|---------:|------------:|--------------:|--------:|--------:|-------------:|------------------:|----------------:|--------------------:|------------:|------------------:|-------------:|---------------:|---------------------------:|-----------------:|------------:|--------------------:|
|      0 | 7.5e+04 |         8.712 |           25 |        1.5 |        192 |    11.92 | 0.006989 |      0.4135 |        0.8445 | 0.1092  | 0.05683 |       0.9811 |            0.9844 |          1.055  |              0.2667 |      0.1014 |            0.1297 |       0.871  |         0.6036 |                     0.8726 |            1.167 |      0.7645 |               2.875 |
|      1 | 7.5e+04 |         8.697 |           25 |        1.5 |        199 |    11.67 | 0.006687 |      0.4253 |        0.8533 | 0.09438 | 0.04164 |       0.9906 |            0.9922 |          1.04   |              0.2573 |      0.1037 |            0.1297 |       0.8552 |         0.6012 |                     0.8726 |            1.13  |      0.7486 |               2.625 |
|      2 | 7.5e+04 |         8.694 |           25 |        1.5 |        211 |    11.62 | 0.006715 |      0.4147 |        0.8595 | 0.08501 | 0.03175 |       0.9975 |            0.9922 |          0.9893 |              0.2917 |      0.121  |            0.1297 |       0.8739 |         0.6489 |                     0.8726 |            1.091 |      0.8103 |               1.75  |

Figures (seed 0): [samples.png](dit_cluster_dinov3_large_khat_s0_step075000_ddim25_A/samples.png), [nearest_real.png](dit_cluster_dinov3_large_khat_s0_step075000_ddim25_A/nearest_real.png), [embedding.png](dit_cluster_dinov3_large_khat_s0_step075000_ddim25_A/embedding.png), [g7_nn_grid.png](dit_cluster_dinov3_large_khat_s0_step075000_ddim25_A/g7_nn_grid.png)
