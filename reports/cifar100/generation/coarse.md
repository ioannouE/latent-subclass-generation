# Generation: coarse (cifar100)

Provenance: git `a3f5c1a75e401869e75fbe383fb9ee894fd6ba7b-dirty`, config `configs/gen_coarse_cifar100.yaml`, seeds [0, 1, 2]. Conflicting images (same photo under different fine labels) are left out of every split: {'train': 68, 'val': 5, 'test': 17} (train / val / test). Scored on test.

## Mean and standard deviation over 3 seeds

| metric                   |     mean |       std |
|:-------------------------|---------:|----------:|
| G1 FID                   | 28.81    | 0.2641    |
| G1 KID                   |  0.0147  | 0.0002938 |
| G1 recall                |  0.5742  | 0.004645  |
| G2 make acc              |  0.7087  | 0.005348  |
| G3 TV                    |  0.1342  | 0.002191  |
| G3 KL                    |  0.05777 | 0.002153  |
| G4 covered               |  0.98    | 0.01      |
| G4 rare covered          |  0.98    | 0.01      |
| G5 excess KID            |  0.9441  | 0.009822  |
| G5 coverage ratio        |  0.4706  | 0.006378  |
| G7 copies                |  0.5413  | 0.00167   |
| G7 copies, real          |  0.7167  | 0         |
| CAS coarse               |  0.7622  | 0.005691  |
| CAS subclass             |  0.1805  | 0.0005615 |
| CAS subclass, real train |  0.8613  | 1.36e-16  |

## Per seed

|   seed |    step |   train_hours |   ddim_steps |   guidance |   G1 FID |   G1 KID |   G1 recall |   G2 make acc |   G3 TV |   G3 KL |   G4 covered |   G4 rare covered |   G5 excess KID |   G5 coverage ratio |   G7 copies |   G7 copies, real |   CAS coarse |   CAS subclass |   CAS subclass, real train |
|-------:|--------:|--------------:|-------------:|-----------:|---------:|---------:|------------:|--------------:|--------:|--------:|-------------:|------------------:|----------------:|--------------------:|------------:|------------------:|-------------:|---------------:|---------------------------:|
|      0 | 1.5e+05 |         1.219 |           25 |        1.5 |    28.54 |  0.01446 |      0.5793 |        0.7141 |  0.1353 | 0.05965 |         0.98 |              0.98 |          0.9343 |              0.477  |      0.5431 |            0.7167 |       0.7676 |         0.1811 |                     0.8613 |
|      1 | 1.5e+05 |         1.196 |           25 |        1.5 |    28.82 |  0.01461 |      0.5702 |        0.7034 |  0.1317 | 0.05542 |         0.99 |              0.99 |          0.944  |              0.4706 |      0.541  |            0.7167 |       0.7627 |         0.18   |                     0.8613 |
|      2 | 1.5e+05 |         1.165 |           25 |        1.5 |    29.06 |  0.01503 |      0.5732 |        0.7087 |  0.1357 | 0.05824 |         0.97 |              0.97 |          0.9539 |              0.4642 |      0.5398 |            0.7167 |       0.7562 |         0.1803 |                     0.8613 |

Figures (seed 0): [samples.png](coarse_s0_step150000_ddim25_A/samples.png), [nearest_real.png](coarse_s0_step150000_ddim25_A/nearest_real.png), [embedding.png](coarse_s0_step150000_ddim25_A/embedding.png), [g7_nn_grid.png](coarse_s0_step150000_ddim25_A/g7_nn_grid.png)
