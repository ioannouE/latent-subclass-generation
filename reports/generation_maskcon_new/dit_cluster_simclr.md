# Generation: dit_cluster_simclr (maskcon_new)

Provenance: git `be67263f63f1e07c41f00580da26e826aee32598-dirty`, config `configs/gen_dit_cluster_simclr_maskcon_new.yaml`, seeds [0, 1, 2]. Conflicting images (same photo under different fine labels) are left out of every split: {'train': 98, 'val': 12, 'test': 101} (train / val / test). Scored on test.

## Mean and standard deviation over 3 seeds

| metric                   |      mean |       std |
|:-------------------------|----------:|----------:|
| G1 FID                   | 11.36     | 0.08799   |
| G1 KID                   |  0.006529 | 6.176e-05 |
| G1 recall                |  0.4001   | 0.007709  |
| G2 make acc              |  0.8638   | 0.00686   |
| G3 TV                    |  0.1284   | 0.003179  |
| G3 KL                    |  0.06297  | 0.005152  |
| G4 covered               |  0.99     | 0.003819  |
| G4 rare covered          |  0.9807   | 0.01193   |
| G5 excess KID            |  1.056    | 0.03227   |
| G5 coverage ratio        |  0.2378   | 0.01149   |
| G7 copies                |  0.1155   | 0.001938  |
| G7 copies, real          |  0.1297   | 0         |
| CAS coarse               |  0.8533   | 0.006593  |
| CAS subclass             |  0.4845   | 0.001692  |
| CAS subclass, real train |  0.8726   | 0         |
| G6 matched KID           |  1.345    | 0.02065   |
| G6 purity                |  0.6315   | 0.004477  |
| G6 unmatched real        |  0        | 0         |

## Per seed

|   seed |    step |   train_hours |   ddim_steps |   guidance |   n_labels |   G1 FID |   G1 KID |   G1 recall |   G2 make acc |   G3 TV |   G3 KL |   G4 covered |   G4 rare covered |   G5 excess KID |   G5 coverage ratio |   G7 copies |   G7 copies, real |   CAS coarse |   CAS subclass |   CAS subclass, real train |   G6 matched KID |   G6 purity |   G6 unmatched real |
|-------:|--------:|--------------:|-------------:|-----------:|-----------:|---------:|---------:|------------:|--------------:|--------:|--------:|-------------:|------------------:|----------------:|--------------------:|------------:|------------------:|-------------:|---------------:|---------------------------:|-----------------:|------------:|--------------------:|
|      0 | 7.5e+04 |         8.686 |           25 |        1.5 |        196 |    11.45 | 0.006543 |      0.4068 |        0.8673 |  0.1249 | 0.05844 |       0.9908 |            0.9833 |           1.059 |              0.2468 |      0.1169 |            0.1297 |       0.8551 |         0.4863 |                     0.8726 |            1.359 |      0.6348 |                   0 |
|      1 | 7.5e+04 |         8.752 |           25 |        1.5 |        196 |    11.28 | 0.006461 |      0.4019 |        0.8683 |  0.1295 | 0.06857 |       0.9858 |            0.9676 |           1.022 |              0.2417 |      0.1133 |            0.1297 |       0.8459 |         0.4844 |                     0.8726 |            1.321 |      0.6264 |                   0 |
|      2 | 7.5e+04 |         8.76  |           25 |        1.5 |        196 |    11.36 | 0.006583 |      0.3917 |        0.8559 |  0.1309 | 0.06188 |       0.9933 |            0.9911 |           1.087 |              0.2249 |      0.1163 |            0.1297 |       0.8587 |         0.4829 |                     0.8726 |            1.354 |      0.6332 |                   0 |

Figures (seed 0): [samples.png](dit_cluster_simclr_s0_step075000_ddim25_A/samples.png), [nearest_real.png](dit_cluster_simclr_s0_step075000_ddim25_A/nearest_real.png), [embedding.png](dit_cluster_simclr_s0_step075000_ddim25_A/embedding.png), [g7_nn_grid.png](dit_cluster_simclr_s0_step075000_ddim25_A/g7_nn_grid.png)
