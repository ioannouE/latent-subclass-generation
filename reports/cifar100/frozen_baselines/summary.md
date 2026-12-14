# FALCON / GEORGE on frozen dinov3_large (ksub's protocol): cifar100, test

Summary written at git `a35bf5a355fb3e7892eb5c69fa775863a97db85b-dirty` from `configs/frozen_baselines_cifar100.yaml`; seeds [0, 1, 2]. **Conflicting images excluded from every split:** {'train': 68, 'val': 5, 'test': 17}

Columns as scripts/summarize_ksub.py. ACC own: FALCON = its fine-classifier argmax on test (uses K); GEORGE = its own clusters on train (its own K, silhouette); george_erm has none. K err over all classes.

| run        | kNN coarse    | probe coarse   | Recall@1      | fine probe    | ACC oracle K   | NMI oracle K   | ACC K-hat (R2)   | NMI K-hat (R2)   | d0/d1         | d1/d2         | var ratio     | ARI boot      | ACC own       | K err         |
|:-----------|:--------------|:---------------|:--------------|:--------------|:---------------|:---------------|:-----------------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| falcon     | 0.969 ± 0.000 | 0.969 ± 0.001  | 0.735 ± 0.002 | 0.886 ± 0.002 | 0.227 ± 0.001  | 0.039 ± 0.000  | 0.218 ± 0.001    | 0.019 ± 0.002    | 0.973 ± 0.001 | 0.083 ± 0.001 | 0.979 ± 0.001 | 0.794 ± 0.022 | 0.215 ± 0.000 | 4.000 ± 0.000 |
| george_erm | 0.968 ± 0.000 | 0.968 ± 0.001  | 0.741 ± 0.004 | 0.889 ± 0.004 | 0.226 ± 0.002  | 0.040 ± 0.002  | 0.219 ± 0.000    | 0.020 ± 0.002    | 0.975 ± 0.001 | 0.081 ± 0.002 | 0.980 ± 0.001 | 0.811 ± 0.002 | nan ± nan     | nan ± nan     |
| george     | 0.967 ± 0.001 | 0.967 ± 0.001  | 0.800 ± 0.010 | 0.927 ± 0.002 | 0.236 ± 0.001  | 0.045 ± 0.002  | 0.221 ± 0.000    | 0.021 ± 0.002    | 0.958 ± 0.003 | 0.100 ± 0.003 | 0.966 ± 0.002 | 0.721 ± 0.026 | 0.592 ± 0.023 | 1.433 ± 0.247 |
