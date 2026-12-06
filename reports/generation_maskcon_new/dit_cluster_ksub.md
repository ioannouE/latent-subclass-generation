# Generation: dit_cluster_ksub (maskcon_new)

Provenance: git `be67263f63f1e07c41f00580da26e826aee32598-dirty`, config `configs/gen_dit_cluster_ksub_maskcon_new.yaml`, seeds [0, 1, 2]. Conflicting images (same photo under different fine labels) are left out of every split: {'train': 98, 'val': 12, 'test': 101} (train / val / test). Scored on test.

## Mean and standard deviation over 3 seeds

| metric                   |      mean |       std |
|:-------------------------|----------:|----------:|
| G1 FID                   | 11.94     | 0.183     |
| G1 KID                   |  0.006952 | 0.0001233 |
| G1 recall                |  0.4144   | 0.0124    |
| G2 make acc              |  0.8401   | 0.003026  |
| G3 TV                    |  0.07923  | 0.002048  |
| G3 KL                    |  0.02918  | 0.0009049 |
| G4 covered               |  0.9946   | 0.001425  |
| G4 rare covered          |  0.9918   | 0.007839  |
| G5 excess KID            |  1.041    | 0.01914   |
| G5 coverage ratio        |  0.2728   | 0.009104  |
| G7 copies                |  0.1002   | 0.008626  |
| G7 copies, real          |  0.1297   | 0         |
| CAS coarse               |  0.8688   | 0.01377   |
| CAS subclass             |  0.6657   | 0.01156   |
| CAS subclass, real train |  0.8726   | 0         |
| G6 matched KID           |  1.2      | 0.01621   |
| G6 purity                |  0.8083   | 0.01203   |
| G6 unmatched real        |  0        | 0         |

## Per seed

|   seed |    step |   train_hours |   ddim_steps |   guidance |   n_labels |   G1 FID |   G1 KID |   G1 recall |   G2 make acc |   G3 TV |   G3 KL |   G4 covered |   G4 rare covered |   G5 excess KID |   G5 coverage ratio |   G7 copies |   G7 copies, real |   CAS coarse |   CAS subclass |   CAS subclass, real train |   G6 matched KID |   G6 purity |   G6 unmatched real |
|-------:|--------:|--------------:|-------------:|-----------:|-----------:|---------:|---------:|------------:|--------------:|--------:|--------:|-------------:|------------------:|----------------:|--------------------:|------------:|------------------:|-------------:|---------------:|---------------------------:|-----------------:|------------:|--------------------:|
|      0 | 7.5e+04 |         8.78  |           25 |        1.5 |        196 |    11.75 | 0.00684  |      0.4287 |        0.8381 | 0.08127 | 0.02975 |       0.995  |            0.9844 |           1.047 |              0.2625 |     0.09025 |            0.1297 |       0.8592 |         0.6544 |                     0.8726 |            1.215 |      0.7964 |                   0 |
|      1 | 7.5e+04 |         8.766 |           25 |        1.5 |        196 |    12.11 | 0.007084 |      0.4073 |        0.8386 | 0.07718 | 0.02814 |       0.9958 |            0.9911 |           1.02  |              0.2798 |     0.105   |            0.1297 |       0.8626 |         0.6775 |                     0.8726 |            1.182 |      0.8079 |                   0 |
|      2 | 7.5e+04 |         8.762 |           25 |        1.5 |        196 |    11.98 | 0.006933 |      0.4072 |        0.8436 | 0.07923 | 0.02965 |       0.9931 |            1      |           1.057 |              0.2761 |     0.1054  |            0.1297 |       0.8845 |         0.6651 |                     0.8726 |            1.202 |      0.8205 |                   0 |

Figures (seed 0): [samples.png](dit_cluster_ksub_s0_step075000_ddim25_A/samples.png), [nearest_real.png](dit_cluster_ksub_s0_step075000_ddim25_A/nearest_real.png), [embedding.png](dit_cluster_ksub_s0_step075000_ddim25_A/embedding.png), [g7_nn_grid.png](dit_cluster_ksub_s0_step075000_ddim25_A/g7_nn_grid.png)
