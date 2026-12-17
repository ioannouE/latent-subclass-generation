# Generation: cluster_dinov3_base (cifar100)

Provenance: git `a3f5c1a75e401869e75fbe383fb9ee894fd6ba7b-dirty`, config `configs/gen_cluster_dinov3_base_cifar100.yaml`, seeds [0, 1, 2]. Conflicting images (same photo under different fine labels) are left out of every split: {'train': 68, 'val': 5, 'test': 17} (train / val / test). Scored on test.

## Mean and standard deviation over 3 seeds

| metric                   |     mean |       std |
|:-------------------------|---------:|----------:|
| G1 FID                   | 27.22    | 0.2591    |
| G1 KID                   |  0.01354 | 0.0003253 |
| G1 recall                |  0.6133  | 0.01174   |
| G2 make acc              |  0.7427  | 0.003892  |
| G3 TV                    |  0.0791  | 0.002988  |
| G3 KL                    |  0.02367 | 0.0004817 |
| G4 covered               |  1       | 0         |
| G4 rare covered          |  1       | 0         |
| G5 excess KID            |  0.8756  | 0.01023   |
| G5 coverage ratio        |  0.514   | 0.002115  |
| G7 copies                |  0.5537  | 0.004891  |
| G7 copies, real          |  0.7167  | 0         |
| CAS coarse               |  0.7861  | 0.004542  |
| CAS subclass             |  0.628   | 0.004153  |
| CAS subclass, real train |  0.8613  | 1.36e-16  |
| G6 matched KID           |  0.9301  | 0.006744  |
| G6 purity                |  0.7752  | 0.006105  |
| G6 unmatched real        |  0       | 0         |

## Per seed

|   seed |    step |   train_hours |   ddim_steps |   guidance |   n_labels |   G1 FID |   G1 KID |   G1 recall |   G2 make acc |   G3 TV |   G3 KL |   G4 covered |   G4 rare covered |   G5 excess KID |   G5 coverage ratio |   G7 copies |   G7 copies, real |   CAS coarse |   CAS subclass |   CAS subclass, real train |   G6 matched KID |   G6 purity |   G6 unmatched real |
|-------:|--------:|--------------:|-------------:|-----------:|-----------:|---------:|---------:|------------:|--------------:|--------:|--------:|-------------:|------------------:|----------------:|--------------------:|------------:|------------------:|-------------:|---------------:|---------------------------:|-----------------:|------------:|--------------------:|
|      0 | 1.5e+05 |         1.312 |           25 |        1.5 |        100 |    27.5  |  0.01374 |      0.621  |        0.743  | 0.07663 | 0.02344 |            1 |                 1 |          0.8874 |              0.5162 |      0.5562 |            0.7167 |       0.7905 |         0.6273 |                     0.8613 |           0.9373 |      0.7778 |                   0 |
|      1 | 1.5e+05 |         1.348 |           25 |        1.5 |        100 |    26.98 |  0.01316 |      0.6193 |        0.7386 | 0.08242 | 0.02422 |            1 |                 1 |          0.869  |              0.512  |      0.5569 |            0.7167 |       0.7815 |         0.6243 |                     0.8613 |           0.924  |      0.7682 |                   0 |
|      2 | 1.5e+05 |         1.371 |           25 |        1.5 |        100 |    27.2  |  0.01371 |      0.5998 |        0.7464 | 0.07825 | 0.02334 |            1 |                 1 |          0.8704 |              0.5139 |      0.5481 |            0.7167 |       0.7862 |         0.6325 |                     0.8613 |           0.929  |      0.7796 |                   0 |

Figures (seed 0): [samples.png](cluster_dinov3_base_s0_step150000_ddim25_A/samples.png), [nearest_real.png](cluster_dinov3_base_s0_step150000_ddim25_A/nearest_real.png), [embedding.png](cluster_dinov3_base_s0_step150000_ddim25_A/embedding.png), [g7_nn_grid.png](cluster_dinov3_base_s0_step150000_ddim25_A/g7_nn_grid.png)
