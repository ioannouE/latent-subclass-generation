# Generation: cluster_dinov3_large (cifar100)

Provenance: git `b59faeb5c8bb8e4291b85e7c78bc7ec5f1a02ac2-dirty`, config `configs/gen_cluster_dinov3_large_cifar100.yaml`, seeds [0, 1, 2]. Conflicting images (same photo under different fine labels) are left out of every split: {'train': 68, 'val': 5, 'test': 17} (train / val / test). Scored on test.

## Mean and standard deviation over 3 seeds

| metric                   |     mean |       std |
|:-------------------------|---------:|----------:|
| G1 FID                   | 27.29    | 0.1076    |
| G1 KID                   |  0.01352 | 9.145e-05 |
| G1 recall                |  0.6015  | 0.004676  |
| G2 make acc              |  0.7408  | 0.004334  |
| G3 TV                    |  0.07952 | 0.003678  |
| G3 KL                    |  0.02175 | 0.001568  |
| G4 covered               |  1       | 0         |
| G4 rare covered          |  1       | 0         |
| G5 excess KID            |  0.883   | 0.01087   |
| G5 coverage ratio        |  0.5111  | 0.006934  |
| G7 copies                |  0.5523  | 0.001873  |
| G7 copies, real          |  0.7167  | 0         |
| CAS coarse               |  0.789   | 0.002621  |
| CAS subclass             |  0.6373  | 0.006767  |
| CAS subclass, real train |  0.8613  | 1.36e-16  |
| G6 matched KID           |  0.9259  | 0.001143  |
| G6 purity                |  0.7867  | 0.005604  |
| G6 unmatched real        |  0       | 0         |

## Per seed

|   seed |    step |   train_hours |   ddim_steps |   guidance |   n_labels |   G1 FID |   G1 KID |   G1 recall |   G2 make acc |   G3 TV |   G3 KL |   G4 covered |   G4 rare covered |   G5 excess KID |   G5 coverage ratio |   G7 copies |   G7 copies, real |   CAS coarse |   CAS subclass |   CAS subclass, real train |   G6 matched KID |   G6 purity |   G6 unmatched real |
|-------:|--------:|--------------:|-------------:|-----------:|-----------:|---------:|---------:|------------:|--------------:|--------:|--------:|-------------:|------------------:|----------------:|--------------------:|------------:|------------------:|-------------:|---------------:|---------------------------:|-----------------:|------------:|--------------------:|
|      0 | 1.5e+05 |         1.178 |           25 |        1.5 |        100 |    27.18 |  0.01347 |      0.605  |        0.7456 | 0.07557 | 0.02032 |            1 |                 1 |          0.8955 |              0.5038 |      0.5502 |            0.7167 |       0.788  |         0.6342 |                     0.8613 |           0.9271 |      0.7911 |                   0 |
|      1 | 1.5e+05 |         1.168 |           25 |        1.5 |        100 |    27.31 |  0.01346 |      0.5962 |        0.7371 | 0.08286 | 0.02343 |            1 |                 1 |          0.8776 |              0.5175 |      0.5538 |            0.7167 |       0.7871 |         0.6327 |                     0.8613 |           0.9248 |      0.7804 |                   0 |
|      2 | 1.5e+05 |         1.168 |           25 |        1.5 |        100 |    27.4  |  0.01362 |      0.6033 |        0.7397 | 0.08012 | 0.02151 |            1 |                 1 |          0.8759 |              0.5121 |      0.5529 |            0.7167 |       0.792  |         0.6451 |                     0.8613 |           0.9258 |      0.7887 |                   0 |

Figures (seed 0): [samples.png](cluster_dinov3_large_s0_step150000_ddim25_A/samples.png), [nearest_real.png](cluster_dinov3_large_s0_step150000_ddim25_A/nearest_real.png), [embedding.png](cluster_dinov3_large_s0_step150000_ddim25_A/embedding.png), [g7_nn_grid.png](cluster_dinov3_large_s0_step150000_ddim25_A/g7_nn_grid.png)
