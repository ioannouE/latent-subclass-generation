# DeepDPM per coarse class on frozen dinov3_large: cifar100

Summary written at git `53ba0ec57088db713d23dee588d1a56d61b99353-dirty` from `configs/deepdpm_cifar100.yaml`; seeds [0, 1, 2]. **Conflicting images excluded from every split:** {'train': 68, 'val': 5, 'test': 17}

PCA dimension chosen on val ACC own: **32**; test scored for it only. K = mean clusters per class on train (true mean 5.00); K err over all classes.

| split   |   dim | acc_own       | k_err         | k             |
|:--------|------:|:--------------|:--------------|:--------------|
| val     |    16 | 0.716 ± 0.005 | 2.650 ± 0.180 | 7.250 ± 0.180 |
| val     |    32 | 0.791 ± 0.004 | 1.017 ± 0.076 | 5.117 ± 0.029 |
| val     |    50 | 0.734 ± 0.005 | 1.117 ± 0.058 | 4.150 ± 0.100 |
| test    |    32 | 0.793 ± 0.004 | 1.017 ± 0.076 | 5.117 ± 0.029 |
