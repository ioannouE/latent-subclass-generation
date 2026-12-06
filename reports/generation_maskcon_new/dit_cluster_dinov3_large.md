# Generation: dit_cluster_dinov3_large (maskcon_new)

Provenance: git `be67263f63f1e07c41f00580da26e826aee32598-dirty`, config `configs/gen_dit_cluster_dinov3_large_maskcon_new.yaml`, seeds [0, 1, 2]. Conflicting images (same photo under different fine labels) are left out of every split: {'train': 98, 'val': 12, 'test': 101} (train / val / test). Scored on test.

## Mean and standard deviation over 3 seeds

| metric                   |      mean |      std |
|:-------------------------|----------:|---------:|
| G1 FID                   | 11.88     | 0.2644   |
| G1 KID                   |  0.006845 | 0.000229 |
| G1 recall                |  0.4112   | 0.01238  |
| G2 make acc              |  0.8507   | 0.004818 |
| G3 TV                    |  0.08388  | 0.002163 |
| G3 KL                    |  0.03692  | 0.008734 |
| G4 covered               |  0.9955   | 0.005829 |
| G4 rare covered          |  0.9944   | 0.004865 |
| G5 excess KID            |  1.018    | 0.05114  |
| G5 coverage ratio        |  0.277    | 0.01665  |
| G7 copies                |  0.1104   | 0.001371 |
| G7 copies, real          |  0.1297   | 0        |
| CAS coarse               |  0.8698   | 0.007422 |
| CAS subclass             |  0.6616   | 0.01197  |
| CAS subclass, real train |  0.8726   | 0        |
| G6 matched KID           |  1.232    | 0.04189  |
| G6 purity                |  0.8046   | 0.004801 |
| G6 unmatched real        |  0.04167  | 0.07217  |

## Per seed

|   seed |    step |   train_hours |   ddim_steps |   guidance |   n_labels |   G1 FID |   G1 KID |   G1 recall |   G2 make acc |   G3 TV |   G3 KL |   G4 covered |   G4 rare covered |   G5 excess KID |   G5 coverage ratio |   G7 copies |   G7 copies, real |   CAS coarse |   CAS subclass |   CAS subclass, real train |   G6 matched KID |   G6 purity |   G6 unmatched real |
|-------:|--------:|--------------:|-------------:|-----------:|-----------:|---------:|---------:|------------:|--------------:|--------:|--------:|-------------:|------------------:|----------------:|--------------------:|------------:|------------------:|-------------:|---------------:|---------------------------:|-----------------:|------------:|--------------------:|
|      0 | 7.5e+04 |         8.977 |           25 |        1.5 |        196 |    11.6  | 0.006592 |      0.4084 |        0.8473 | 0.0814  | 0.04655 |       0.9889 |            0.9911 |          0.9593 |              0.2962 |      0.1115 |            0.1297 |       0.8741 |         0.6699 |                     0.8726 |            1.184 |      0.8041 |               0     |
|      1 | 7.5e+04 |         9.01  |           25 |        1.5 |        196 |    12.13 | 0.007039 |      0.4004 |        0.8486 | 0.08536 | 0.03473 |       1      |            1      |          1.046  |              0.2681 |      0.1089 |            0.1297 |       0.8741 |         0.6671 |                     0.8726 |            1.255 |      0.8096 |               0.125 |
|      2 | 7.5e+04 |         8.908 |           25 |        1.5 |        196 |    11.91 | 0.006903 |      0.4247 |        0.8562 | 0.08489 | 0.02949 |       0.9975 |            0.9922 |          1.049  |              0.2667 |      0.1109 |            0.1297 |       0.8612 |         0.6479 |                     0.8726 |            1.257 |      0.8001 |               0     |

Figures (seed 0): [samples.png](dit_cluster_dinov3_large_s0_step075000_ddim25_A/samples.png), [nearest_real.png](dit_cluster_dinov3_large_s0_step075000_ddim25_A/nearest_real.png), [embedding.png](dit_cluster_dinov3_large_s0_step075000_ddim25_A/embedding.png), [g7_nn_grid.png](dit_cluster_dinov3_large_s0_step075000_ddim25_A/g7_nn_grid.png)
