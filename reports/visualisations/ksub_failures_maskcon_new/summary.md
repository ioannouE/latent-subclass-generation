# ksub failures on test: maskcon_new

Written at git `ba1a68ae3c6a2b5f3864cbbee3a9ff46207d4421-dirty` from `configs/ksub_failures_maskcon_new.yaml`; seeds [0, 1, 2]. **211 conflicting images ({'train': 98, 'val': 12, 'test': 101})
are excluded from every split.** Runs (cluster file stem / feature stem): `DINOv3-L k-means` = ksub_frozen_bodytype_new_large_refresh / dinov3_large; `DINOv3-L diffusion` = ksub_frozen_bodytype_new_large_recluster_diff / dinov3_large; `ksub final` = ksub_tau0025_bodytype_new_large_refresh / ksub_tau0025_bodytype_new_large_refresh_s{seed}; `ksub sub_var_coarse01 diffusion` = ksub_sub_var_coarse01_bodytype_new_large_recluster_diff / ksub_sub_var_coarse01_bodytype_new_large_recluster_diff_s{seed}; `ksub grid sub2 c0.1 f0.5` = ksub_sub2_c01_f05_bodytype_new_large_grid / ksub_sub2_c01_f05_bodytype_new_large_grid_s{seed}; `ksub grid sub1 c0.1 f0.75` = ksub_sub1_c01_f075_bodytype_new_large_grid / ksub_sub1_c01_f075_bodytype_new_large_grid_s{seed}. ksub runs: the val-chosen ksub final and the three ksub runs with the highest test ACC own. All were scored on test with settings fixed in advance and are not ranked; they are picked here for diagnosis only, not model selection. References: frozen DINOv3-L clustered with K_c by k-means and by diffusion maps (the strongest training-free baseline).

Matched share = share of a subclass's test images in its Hungarian-matched own cluster; failed = < 0.5. Category against
`DINOv3-L k-means`: run only = the run fails and the reference does not; shared = both fail; fixed = only the reference fails.
Partner = the other subclass with most images in the subclass's largest own cluster (seed 0). kNN coarse = kNN@20 on train.

## ACC own per coarse class (mean over seeds)

| coarse_name   |   DINOv3-L k-means |   DINOv3-L diffusion |   ksub final |   ksub sub_var_coarse01 diffusion |   ksub grid sub2 c0.1 f0.5 |   ksub grid sub1 c0.1 f0.75 |
|:--------------|-------------------:|---------------------:|-------------:|----------------------------------:|---------------------------:|----------------------------:|
| Cab           |              0.709 |                0.778 |        0.78  |                             0.779 |                      0.75  |                       0.802 |
| Convertible   |              0.795 |                0.827 |        0.792 |                             0.813 |                      0.796 |                       0.794 |
| Coupe         |              0.768 |                0.759 |        0.781 |                             0.756 |                      0.814 |                       0.802 |
| Hatchback     |              0.936 |                0.993 |        0.957 |                             0.995 |                      0.961 |                       0.979 |
| SUV           |              0.845 |                0.931 |        0.86  |                             0.915 |                      0.891 |                       0.86  |
| Sedan         |              0.738 |                0.808 |        0.761 |                             0.795 |                      0.797 |                       0.774 |
| Van           |              0.709 |                0.694 |        0.727 |                             0.696 |                      0.7   |                       0.701 |
| Wagon         |              0.837 |                0.842 |        0.845 |                             0.853 |                      0.863 |                       0.853 |

## Own clusters K per coarse class (mean over seeds; all splits)

| coarse_name   |   K_c |   DINOv3-L k-means |   DINOv3-L diffusion |   ksub final |   ksub sub_var_coarse01 diffusion |   ksub grid sub2 c0.1 f0.5 |   ksub grid sub1 c0.1 f0.75 |
|:--------------|------:|-------------------:|---------------------:|-------------:|----------------------------------:|---------------------------:|----------------------------:|
| Cab           |    18 |                 18 |                   18 |           18 |                                18 |                         18 |                          18 |
| Convertible   |    30 |                 30 |                   30 |           30 |                                30 |                         30 |                          30 |
| Coupe         |    29 |                 29 |                   29 |           29 |                                29 |                         29 |                          29 |
| Hatchback     |    14 |                 14 |                   14 |           14 |                                14 |                         14 |                          14 |
| SUV           |    36 |                 36 |                   36 |           36 |                                36 |                         36 |                          36 |
| Sedan         |    50 |                 50 |                   50 |           50 |                                50 |                         50 |                          50 |
| Van           |    13 |                 13 |                   13 |           13 |                                13 |                         13 |                          13 |
| Wagon         |     6 |                  6 |                    6 |            6 |                                 6 |                          6 |                           6 |

## Subclasses per category

| run                             |   fixed |   ok |   run only |   shared |
|:--------------------------------|--------:|-----:|-----------:|---------:|
| DINOv3-L k-means                |       0 |  163 |          0 |       33 |
| DINOv3-L diffusion              |      15 |  159 |          4 |       18 |
| ksub final                      |      14 |  155 |          8 |       19 |
| ksub sub_var_coarse01 diffusion |      15 |  161 |          2 |       18 |
| ksub grid sub2 c0.1 f0.5        |      17 |  154 |          9 |       16 |
| ksub grid sub1 c0.1 f0.75       |      11 |  157 |          6 |       22 |

## ksub final: largest losses against DINOv3-L k-means

| coarse_name   | fine_name                                     |   n |   ref |   matched | seeds          | partner_name                                           |
|:--------------|:----------------------------------------------|----:|------:|----------:|:---------------|:-------------------------------------------------------|
| Convertible   | Maybach Landaulet Convertible 2012            |  29 | 0.667 |     0     | 0.00 0.00 0.00 | Bentley Continental Supersports Conv. Convertible 2012 |
| Cab           | Chevrolet Silverado 1500 Hybrid Crew Cab 2012 |  39 | 0.786 |     0.128 | 0.00 0.38 0.00 | Chevrolet Silverado 1500 Regular Cab 2012              |
| Sedan         | Hyundai Accent Sedan 2012                     |  24 | 0.625 |     0.028 | 0.04 0.00 0.04 | Hyundai Sonata Hybrid Sedan 2012                       |
| SUV           | BMW X5 SUV 2007                               |  41 | 0.756 |     0.252 | 0.76 0.00 0.00 | BMW X6 SUV 2012                                        |
| Sedan         | Buick Regal GS 2012                           |  35 | 0.724 |     0.438 | 0.31 0.31 0.69 | Buick Verano Sedan 2012                                |
| Cab           | Chevrolet Silverado 1500 Extended Cab 2012    |  43 | 0.527 |     0.264 | 0.47 0.00 0.33 | Chevrolet Silverado 1500 Hybrid Crew Cab 2012          |
| Sedan         | Toyota Corolla Sedan 2012                     |  42 | 0.587 |     0.492 | 0.64 0.67 0.17 | nan                                                    |
| Convertible   | Jaguar XK XKR 2012                            |  46 | 0.507 |     0.478 | 0.52 0.46 0.46 | nan                                                    |

## ksub final: hardest shared failures

| coarse_name   | fine_name                                       |   n |   ref |   matched | seeds          | partner_name                             |
|:--------------|:------------------------------------------------|----:|------:|----------:|:---------------|:-----------------------------------------|
| Coupe         | Audi TT RS Coupe 2012                           |  35 | 0.143 |     0     | 0.00 0.00 0.00 | Audi TTS Coupe 2012                      |
| SUV           | Chevrolet Tahoe Hybrid SUV 2012                 |  37 | 0     |     0.018 | 0.00 0.05 0.00 | GMC Yukon Hybrid SUV 2012                |
| Coupe         | Lamborghini Reventon Coupe 2008                 |  36 | 0.009 |     0.074 | 0.17 0.06 0.00 | Lamborghini Aventador Coupe 2012         |
| Van           | Chevrolet Express Cargo Van 2007                |  26 | 0     |     0.179 | 0.00 0.00 0.54 | GMC Savana Van 2012                      |
| Convertible   | Chevrolet Corvette Ron Fellows Edition Z06 2007 |  37 | 0.459 |     0.234 | 0.00 0.70 0.00 | Chevrolet Corvette ZR1 2012              |
| Sedan         | Acura RL Sedan 2012                             |  29 | 0.138 |     0.241 | 0.00 0.72 0.00 | Acura TSX Sedan 2012                     |
| Convertible   | Aston Martin Virage Convertible 2012            |  33 | 0.202 |     0.253 | 0.24 0.24 0.27 | Aston Martin V8 Vantage Convertible 2012 |
| Coupe         | Bentley Continental GT Coupe 2007               |  43 | 0.256 |     0.271 | 0.28 0.26 0.28 | Bentley Continental GT Coupe 2012        |
| Coupe         | Audi A5 Coupe 2012                              |  35 | 0.324 |     0.286 | 0.00 0.00 0.86 | Audi S5 Coupe 2012                       |
| Sedan         | Audi S6 Sedan 2011                              |  46 | 0.333 |     0.297 | 0.89 0.00 0.00 | Audi S4 Sedan 2007                       |
| Van           | Chevrolet Express Van 2007                      |  33 | 0.333 |     0.303 | 0.30 0.30 0.30 | GMC Savana Van 2012                      |
| Wagon         | Dodge Caliber Wagon 2012                        |  35 | 0.314 |     0.314 | 0.31 0.31 0.31 | Dodge Caliber Wagon 2007                 |
| Coupe         | Aston Martin Virage Coupe 2012                  |  37 | 0.342 |     0.351 | 0.32 0.38 0.35 | Aston Martin V8 Vantage Coupe 2012       |
| Sedan         | Mercedes-Benz E-Class Sedan 2012                |  43 | 0.171 |     0.357 | 0.19 0.70 0.19 | Mercedes-Benz C-Class Sedan 2012         |
| Sedan         | BMW ActiveHybrid 5 Sedan 2012                   |  34 | 0.225 |     0.431 | 0.35 0.00 0.94 | BMW 3 Series Sedan 2012                  |

## ksub final: most frequent coarse confusions (kNN@20, share of the true class)

| true_name   | pred_name   |   rate |   rate_ref |
|:------------|:------------|-------:|-----------:|
| Wagon       | Sedan       | 0.0526 |     0.1701 |
| Hatchback   | Coupe       | 0.0461 |     0.042  |
| Coupe       | Convertible | 0.0251 |     0.0531 |
