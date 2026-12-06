# Generation: dit_cluster_dinov3_base (maskcon_new)

Provenance: git `be67263f63f1e07c41f00580da26e826aee32598-dirty`, config `configs/gen_dit_cluster_dinov3_base_maskcon_new.yaml`, seeds [0, 1, 2]. Conflicting images (same photo under different fine labels) are left out of every split: {'train': 98, 'val': 12, 'test': 101} (train / val / test). Scored on test.

## Mean and standard deviation over 3 seeds

| metric                   |      mean |       std |
|:-------------------------|----------:|----------:|
| G1 FID                   | 11.76     | 0.08613   |
| G1 KID                   |  0.006788 | 4.072e-05 |
| G1 recall                |  0.4111   | 0.003282  |
| G2 make acc              |  0.8524   | 0.0008522 |
| G3 TV                    |  0.09636  | 0.004297  |
| G3 KL                    |  0.0407   | 0.003746  |
| G4 covered               |  0.9938   | 0.003495  |
| G4 rare covered          |  0.9892   | 0.005155  |
| G5 excess KID            |  1.006    | 0.04395   |
| G5 coverage ratio        |  0.2729   | 0.02583   |
| G7 copies                |  0.111    | 0.008131  |
| G7 copies, real          |  0.1297   | 0         |
| CAS coarse               |  0.8656   | 0.006478  |
| CAS subclass             |  0.6173   | 0.002284  |
| CAS subclass, real train |  0.8726   | 0         |
| G6 matched KID           |  1.237    | 0.04739   |
| G6 purity                |  0.7687   | 0.0135    |
| G6 unmatched real        |  0        | 0         |

## Per seed

|   seed |    step |   train_hours |   ddim_steps |   guidance |   n_labels |   G1 FID |   G1 KID |   G1 recall |   G2 make acc |   G3 TV |   G3 KL |   G4 covered |   G4 rare covered |   G5 excess KID |   G5 coverage ratio |   G7 copies |   G7 copies, real |   CAS coarse |   CAS subclass |   CAS subclass, real train |   G6 matched KID |   G6 purity |   G6 unmatched real |
|-------:|--------:|--------------:|-------------:|-----------:|-----------:|---------:|---------:|------------:|--------------:|--------:|--------:|-------------:|------------------:|----------------:|--------------------:|------------:|------------------:|-------------:|---------------:|---------------------------:|-----------------:|------------:|--------------------:|
|      0 | 7.5e+04 |         8.708 |           25 |        1.5 |        196 |    11.75 | 0.00683  |      0.4077 |        0.8516 | 0.09779 | 0.04294 |       0.9906 |            0.9922 |          1.023  |              0.2733 |      0.1059 |            0.1297 |       0.8698 |         0.6169 |                     0.8726 |            1.277 |      0.7536 |                   0 |
|      1 | 7.5e+04 |         8.75  |           25 |        1.5 |        196 |    11.68 | 0.006785 |      0.4142 |        0.8533 | 0.09153 | 0.03637 |       0.9933 |            0.9833 |          0.9562 |              0.2985 |      0.1204 |            0.1297 |       0.8581 |         0.6197 |                     0.8726 |            1.185 |      0.7795 |                   0 |
|      2 | 7.5e+04 |         8.787 |           25 |        1.5 |        196 |    11.85 | 0.006748 |      0.4113 |        0.8522 | 0.09975 | 0.04277 |       0.9975 |            0.9922 |          1.039  |              0.2469 |      0.1067 |            0.1297 |       0.8687 |         0.6152 |                     0.8726 |            1.248 |      0.7731 |                   0 |

Figures (seed 0): [samples.png](dit_cluster_dinov3_base_s0_step075000_ddim25_A/samples.png), [nearest_real.png](dit_cluster_dinov3_base_s0_step075000_ddim25_A/nearest_real.png), [embedding.png](dit_cluster_dinov3_base_s0_step075000_ddim25_A/embedding.png), [g7_nn_grid.png](dit_cluster_dinov3_base_s0_step075000_ddim25_A/g7_nn_grid.png)
