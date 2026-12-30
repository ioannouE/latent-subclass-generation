# G-0c pilot: rcg_pilot_coarse_official

Provenance: git `92716fe24e836a44ea3770a7ffcf5bc5e6c4541d-dirty`, seed 0, config `configs/gen_rcg_pilot_official_sampler_maskcon_new.yaml`, label scheme `maskcon_new`. Conflicting images (same photo under different fine labels) are left out of every split: {'train': 98, 'val': 12, 'test': 101} (train / val / test).

Every set is scored against **val** (G1, G3: val reference; G4/G5/G7: train as usual); test is not used. G1 is computed at n = 803 (the val size), so FID is biased upwards: compare rows, not absolute values; KID is unbiased.

## Autoencoders: val reconstructions

| name         |   psnr |   G1 FID |   G1 KID |   G1 recall |   G2 make acc |   E1 fine acc (generated) |   E1 fine acc (real val) |
|:-------------|-------:|---------:|---------:|------------:|--------------:|--------------------------:|-------------------------:|
| recon_own    |  22.68 |    28.08 | 0.008375 |      0.9141 |        0.6953 |                    0.538  |                   0.8468 |
| recon_sd_vae |  22.56 |    21.66 | 0.005113 |      0.9988 |        0.7997 |                    0.6887 |                   0.8468 |

## Coarse-only latent diffusion (rcg_pilot_coarse_official): val metrics against training step

|     step |   ddim_steps |   sampling_seconds |   G1 FID |   G1 KID |   G1 recall |   G2 make acc |   G3 TV |   G4 covered |   G5 excess KID |   G5 coverage ratio |   G7 copies |   G7 copies, real |   CAS coarse |   CAS subclass |
|---------:|-------------:|-------------------:|---------:|---------:|------------:|--------------:|--------:|-------------:|----------------:|--------------------:|------------:|------------------:|-------------:|---------------:|
| 2.5e+04  |          250 |               1087 |    96.36 | 0.07204  |      0.4334 |        0.2683 |  0.3664 |       0.129  |           3.906 |              0.1928 |      0.002  |            0.1345 |       0.4649 |        0.05108 |
| 5e+04    |          250 |               1061 |    26.74 | 0.005351 |      0.4795 |        0.4522 |  0.2561 |       0.444  |           1.254 |              0.8034 |      0.1394 |            0.1345 |       0.5952 |        0.05109 |
| 7.5e+04  |          250 |               1061 |    29.78 | 0.007588 |      0.4309 |        0.467  |  0.2796 |       0.4627 |           1.356 |              0.6795 |      0.1584 |            0.1345 |       0.6247 |        0.06063 |
| 1e+05    |          250 |               1063 |    32.89 | 0.009961 |      0.3624 |        0.469  |  0.2938 |       0.4558 |           1.565 |              0.7375 |      0.1524 |            0.1345 |       0.6087 |        0.0544  |
| 1.25e+05 |          250 |               1064 |    34.88 | 0.01172  |      0.3101 |        0.4625 |  0.3084 |       0.3641 |           1.715 |              0.7058 |      0.1406 |            0.1345 |       0.6106 |        0.06364 |
| 1.5e+05  |          250 |               1064 |    35.98 | 0.01278  |      0.3014 |        0.468  |  0.2986 |       0.4014 |           1.7   |              0.6408 |      0.1276 |            0.1345 |       0.6153 |        0.05896 |
