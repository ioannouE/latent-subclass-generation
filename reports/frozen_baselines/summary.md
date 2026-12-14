# FALCON / GEORGE on frozen dinov3_large (ksub's protocol): maskcon_new, test

Summary written at git `a35bf5a355fb3e7892eb5c69fa775863a97db85b-dirty` from `configs/frozen_baselines_maskcon_new.yaml`; seeds [0, 1, 2]. **Conflicting images excluded from every split:** {'train': 98, 'val': 12, 'test': 101}

Columns as scripts/summarize_ksub.py. ACC own: FALCON = its fine-classifier argmax on test (uses K); GEORGE = its own clusters on train (its own K, silhouette); george_erm has none. K err over all classes.

| run        | kNN coarse    | probe coarse   | Recall@1      | fine probe    | ACC oracle K   | NMI oracle K   | ACC K-hat (R2)   | NMI K-hat (R2)   | d0/d1         | d1/d2         | var ratio     | ARI boot      | ACC own       | K err          |
|:-----------|:--------------|:---------------|:--------------|:--------------|:---------------|:---------------|:-----------------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|
| falcon     | 0.983 ± 0.000 | 0.983 ± 0.000  | 0.779 ± 0.003 | 0.575 ± 0.017 | 0.193 ± 0.006  | 0.233 ± 0.012  | 0.087 ± 0.001    | 0.032 ± 0.003    | 0.860 ± 0.005 | 0.042 ± 0.000 | 0.881 ± 0.005 | 0.486 ± 0.017 | 0.083 ± 0.000 | 23.500 ± 0.000 |
| george_erm | 0.984 ± 0.001 | 0.984 ± 0.001  | 0.754 ± 0.002 | 0.681 ± 0.009 | 0.181 ± 0.004  | 0.207 ± 0.009  | 0.087 ± 0.000    | 0.033 ± 0.001    | 0.864 ± 0.001 | 0.044 ± 0.001 | 0.882 ± 0.001 | 0.467 ± 0.020 | nan ± nan     | nan ± nan      |
| george     | 0.984 ± 0.001 | 0.984 ± 0.000  | 0.812 ± 0.005 | 0.777 ± 0.005 | 0.246 ± 0.028  | 0.310 ± 0.037  | 0.088 ± 0.001    | 0.036 ± 0.002    | 0.813 ± 0.015 | 0.053 ± 0.003 | 0.827 ± 0.015 | 0.496 ± 0.021 | 0.295 ± 0.033 | 18.083 ± 2.353 |
