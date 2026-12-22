# ksub (known-K subclass baseline): maskcon_new, frozen lejepa_bodytype_new_large_s0, test

**K unknown**: every run uses a label-free K-hat per coarse class, estimated per seed on the frozen train features (estimate_k {'criterion': 'pooled'}, k_max 60); trained with ceil(k_over x K-hat) prototypes (K train), final assignment with K-hat re-estimated on the trained train z (k_max 60; K); methods with `readout: frozen` keep the frozen-feature K-hat (k-means on the trained train z) (fine labels are otherwise used for evaluation only).
Provenance: summary written at git `cad520f8acf9f1ff6fe7256d8a4dc9a878dced15` from `configs/ksub_maskcon_new_lejepa_pool.yaml`; training git ['cad520f8acf9f1ff6fe7256d8a4dc9a878dced15'], R1-R5 git ['cad520f8acf9f1ff6fe7256d8a4dc9a878dced15'];
seeds [0, 1, 2]; dataset manifest `053a42cff21ab0f03c69b2c250be3e71672b9ba87740686f3e78d7fd75912fea`. **211 conflicting images ({'train': 98, 'val': 12, 'test': 101}) are excluded from every split**
(the `maskcon_new` exclusion list, configs/labels.yaml). Per-run R1-R5 (with CIs): `<run>_256/`; per seed: `summary.csv`.

Mean ± std over seeds of macro means over coarse classes. kNN coarse / probe coarse = R1 kNN@20 / linear probe; Recall@1 / fine probe = R2 within class; ACC / NMI oracle K = R2 k-means with K_c on z (per-class
PCA-50); ACC / NMI K-hat (R2) = R2's own label-free k-means (silhouette K-hat, k_max 60; not the run's readout); d0/d1, d1/d2 = R3; var ratio = R4; ARI boot = R5; ACC own = Hungarian ACC of the model's own assignment argmax_g r_ig (frozen:
nearest k-means centroid of the train features), with the run's own K; K err = mean |K - K_c| over classes; K (per class) = mean over seeds. Classes with K_c = 1 are left out of the clustering columns.

| run    | kNN coarse    | probe coarse   | Recall@1      | fine probe    | ACC oracle K   | NMI oracle K   | ACC K-hat (R2)   | NMI K-hat (R2)   | d0/d1         | d1/d2         | var ratio     | ARI boot      | ACC own       | K err         |
|:-------|:--------------|:---------------|:--------------|:--------------|:---------------|:---------------|:-----------------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| frozen | 0.937 ± 0.000 | 0.971 ± 0.000  | 0.932 ± 0.000 | 0.947 ± 0.000 | 0.788 ± 0.000  | 0.872 ± 0.000  | 0.714 ± 0.000    | 0.855 ± 0.000    | 0.453 ± 0.000 | 0.896 ± 0.000 | 0.467 ± 0.000 | 0.845 ± 0.000 | 0.760 ± 0.003 | 2.417 ± 0.938 |
| a2f    | 0.969 ± 0.002 | 0.973 ± 0.001  | 0.929 ± 0.001 | 0.944 ± 0.001 | 0.814 ± 0.012  | 0.880 ± 0.006  | 0.755 ± 0.018    | 0.867 ± 0.007    | 0.462 ± 0.004 | 0.953 ± 0.001 | 0.475 ± 0.004 | 0.917 ± 0.006 | 0.799 ± 0.018 | 2.417 ± 0.938 |

## Per class (mean over seeds; all metrics: `per_class.csv`)

| coarse_name   |   K_c |   n_test |   frozen ACC oracle K |   a2f ACC oracle K |   frozen ACC K-hat (R2) |   a2f ACC K-hat (R2) |   frozen ACC own |   a2f ACC own |   frozen K |   a2f K |   frozen K train |   a2f K train |
|:--------------|------:|---------:|----------------------:|-------------------:|------------------------:|---------------------:|-----------------:|--------------:|-----------:|--------:|-----------------:|--------------:|
| Cab           |    18 |      744 |                 0.684 |              0.791 |                   0.612 |                0.709 |            0.677 |         0.767 |     20.333 |  20.333 |           20.333 |        40.667 |
| Sedan         |    50 |     2026 |                 0.703 |              0.786 |                   0.701 |                0.667 |            0.694 |         0.766 |     55     |  55     |           55     |       110     |
| SUV           |    36 |     1488 |                 0.826 |              0.864 |                   0.81  |                0.84  |            0.824 |         0.866 |     40.667 |  40.667 |           40.667 |        81.333 |
| Convertible   |    30 |     1176 |                 0.821 |              0.801 |                   0.704 |                0.805 |            0.761 |         0.803 |     31.667 |  31.667 |           31.667 |        63.333 |
| Coupe         |    29 |     1167 |                 0.757 |              0.796 |                   0.712 |                0.779 |            0.729 |         0.784 |     31.667 |  31.667 |           31.667 |        63.333 |
| Hatchback     |    14 |      571 |                 0.993 |              0.987 |                   0.664 |                0.939 |            0.919 |         0.945 |     15.333 |  15.333 |           15.333 |        30.667 |
| Wagon         |     6 |      241 |                 0.842 |              0.784 |                   0.838 |                0.64  |            0.813 |         0.78  |      6.333 |   6.333 |            6.333 |        12.667 |
| Van           |    13 |      527 |                 0.676 |              0.705 |                   0.674 |                0.659 |            0.662 |         0.683 |     14.333 |  14.333 |           14.333 |        28.667 |
