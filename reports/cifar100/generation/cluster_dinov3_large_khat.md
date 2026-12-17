# Generation: cluster_dinov3_large_khat (cifar100)

Provenance: git `b59faeb5c8bb8e4291b85e7c78bc7ec5f1a02ac2-dirty`, config `configs/gen_cluster_dinov3_large_khat_cifar100.yaml`, seeds [0, 1, 2]. Conflicting images (same photo under different fine labels) are left out of every split: {'train': 68, 'val': 5, 'test': 17} (train / val / test). Scored on test.

## Mean and standard deviation over 3 seeds

| metric                   |     mean |       std |
|:-------------------------|---------:|----------:|
| G1 FID                   | 27.21    | 0.1871    |
| G1 KID                   |  0.01335 | 0.0002123 |
| G1 recall                |  0.6023  | 0.002862  |
| G2 make acc              |  0.7408  | 0.002339  |
| G3 TV                    |  0.07691 | 0.002191  |
| G3 KL                    |  0.0226  | 0.0007334 |
| G4 covered               |  0.9967  | 0.005774  |
| G4 rare covered          |  0.9967  | 0.005774  |
| G5 excess KID            |  0.8807  | 0.006592  |
| G5 coverage ratio        |  0.5122  | 0.01233   |
| G7 copies                |  0.558   | 0.007396  |
| G7 copies, real          |  0.7167  | 0         |
| CAS coarse               |  0.7945  | 0.009259  |
| CAS subclass             |  0.5585  | 0.00456   |
| CAS subclass, real train |  0.8613  | 1.36e-16  |
| G6 matched KID           |  0.8879  | 0.004872  |
| G6 purity                |  0.7518  | 0.002669  |
| G6 unmatched real        |  0.45    | 0         |

## Per seed

|   seed |    step |   train_hours |   ddim_steps |   guidance |   n_labels |   G1 FID |   G1 KID |   G1 recall |   G2 make acc |   G3 TV |   G3 KL |   G4 covered |   G4 rare covered |   G5 excess KID |   G5 coverage ratio |   G7 copies |   G7 copies, real |   CAS coarse |   CAS subclass |   CAS subclass, real train |   G6 matched KID |   G6 purity |   G6 unmatched real |
|-------:|--------:|--------------:|-------------:|-----------:|-----------:|---------:|---------:|------------:|--------------:|--------:|--------:|-------------:|------------------:|----------------:|--------------------:|------------:|------------------:|-------------:|---------------:|---------------------------:|-----------------:|------------:|--------------------:|
|      0 | 1.5e+05 |         1.176 |           25 |        1.5 |        143 |    27.34 |  0.01341 |      0.6002 |        0.7418 | 0.07848 | 0.02316 |         1    |              1    |          0.8806 |              0.524  |      0.554  |            0.7167 |       0.8    |         0.5532 |                     0.8613 |           0.8933 |      0.7491 |                0.45 |
|      1 | 1.5e+05 |         1.169 |           25 |        1.5 |        141 |    27.28 |  0.01353 |      0.6055 |        0.7424 | 0.07441 | 0.02177 |         1    |              1    |          0.8874 |              0.4994 |      0.5534 |            0.7167 |       0.7838 |         0.5609 |                     0.8613 |           0.884  |      0.7544 |                0.45 |
|      2 | 1.5e+05 |         1.168 |           25 |        1.5 |        145 |    26.99 |  0.01311 |      0.601  |        0.7381 | 0.07785 | 0.02288 |         0.99 |              0.99 |          0.8742 |              0.5134 |      0.5665 |            0.7167 |       0.7997 |         0.5614 |                     0.8613 |           0.8863 |      0.752  |                0.45 |

Figures (seed 0): [samples.png](cluster_dinov3_large_khat_s0_step150000_ddim25_A/samples.png), [nearest_real.png](cluster_dinov3_large_khat_s0_step150000_ddim25_A/nearest_real.png), [embedding.png](cluster_dinov3_large_khat_s0_step150000_ddim25_A/embedding.png), [g7_nn_grid.png](cluster_dinov3_large_khat_s0_step150000_ddim25_A/g7_nn_grid.png)
