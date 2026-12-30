# G-0c pilot: repa_pilot_coarse

Provenance: git `a17c154d7592423d81838b53541c80f7c0c130e9-dirty`, seed 0, config `configs/gen_repa_pilot_maskcon_new.yaml`, label scheme `maskcon_new`. Conflicting images (same photo under different fine labels) are left out of every split: {'train': 98, 'val': 12, 'test': 101} (train / val / test).

Every set is scored against **val** (G1, G3: val reference; G4/G5/G7: train as usual); test is not used. G1 is computed at n = 803 (the val size), so FID is biased upwards: compare rows, not absolute values; KID is unbiased.

## Autoencoders: val reconstructions

| name         |   psnr |   G1 FID |   G1 KID |   G1 recall |   G2 make acc |   E1 fine acc (generated) |   E1 fine acc (real val) |
|:-------------|-------:|---------:|---------:|------------:|--------------:|--------------------------:|-------------------------:|
| recon_own    |  22.68 |    28.08 | 0.008375 |      0.9141 |        0.6953 |                    0.538  |                   0.8468 |
| recon_sd_vae |  22.56 |    21.66 | 0.005113 |      0.9988 |        0.7997 |                    0.6887 |                   0.8468 |

## Coarse-only latent diffusion (repa_pilot_coarse): val metrics against training step

|     step |   ddim_steps |   sampling_seconds |   G1 FID |   G1 KID |   G1 recall |   G2 make acc |   G3 TV |   G4 covered |   G5 excess KID |   G5 coverage ratio |   G7 copies |   G7 copies, real |   CAS coarse |   CAS subclass |
|---------:|-------------:|-------------------:|---------:|---------:|------------:|--------------:|--------:|-------------:|----------------:|--------------------:|------------:|------------------:|-------------:|---------------:|
| 2.5e+04  |          250 |               1250 |   117.5  | 0.08911  |      0.1034 |        0.6076 |  0.4604 |       0.2365 |          3.601  |              0.1596 |      0      |            0.1345 |       0.7548 |        0.07732 |
| 5e+04    |          250 |               1244 |    35.29 | 0.01252  |      0.4172 |        0.8759 |  0.2896 |       0.7843 |          1.521  |              0.8057 |      0.1648 |            0.1345 |       0.8333 |        0.07732 |
| 7.5e+04  |          250 |               1245 |    37.71 | 0.01319  |      0.7061 |        0.9003 |  0.2233 |       0.9637 |          1.034  |              0.9275 |      0.4076 |            0.1345 |       0.8793 |        0.07732 |
| 1e+05    |          250 |               1245 |    33.77 | 0.008963 |      0.7372 |        0.929  |  0.1658 |       0.9975 |          0.7748 |              0.9647 |      0.5952 |            0.1345 |       0.883  |        0.07952 |
| 1.25e+05 |          250 |               1247 |    30.74 | 0.006524 |      0.7709 |        0.9402 |  0.1283 |       1      |          0.6546 |              0.9672 |      0.7058 |            0.1345 |       0.8909 |        0.07732 |
| 1.5e+05  |          250 |               1248 |    28.07 | 0.004559 |      0.7709 |        0.9596 |  0.1179 |       1      |          0.6216 |              0.9678 |      0.7722 |            0.1345 |       0.8804 |        0.07732 |
