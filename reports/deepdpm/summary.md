# DeepDPM per coarse class on frozen dinov3_large: maskcon_new

Summary written at git `53ba0ec57088db713d23dee588d1a56d61b99353-dirty` from `configs/deepdpm_maskcon_new.yaml`; seeds [0, 1, 2]. **Conflicting images excluded from every split:** {'train': 98, 'val': 12, 'test': 101}

PCA dimension chosen on val ACC own: **16**; test scored for it only. K = mean clusters per class on train (true mean 24.50); K err over all classes.

| split   |   dim | acc_own       | k_err          | k              |
|:--------|------:|:--------------|:---------------|:---------------|
| val     |    16 | 0.492 ± 0.017 | 11.917 ± 0.191 | 12.583 ± 0.191 |
| val     |    32 | 0.303 ± 0.012 | 17.583 ± 0.191 | 6.917 ± 0.191  |
| val     |    50 | 0.223 ± 0.012 | 20.042 ± 0.315 | 4.458 ± 0.315  |
| test    |    16 | 0.476 ± 0.018 | 11.917 ± 0.191 | 12.583 ± 0.191 |
