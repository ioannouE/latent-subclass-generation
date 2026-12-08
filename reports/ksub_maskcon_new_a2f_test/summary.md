# ksub (known-K subclass baseline): maskcon_new, frozen dinov3_large, test

**K unknown**: every run uses a label-free K-hat per coarse class, estimated per seed on the frozen train features (estimate_k silhouette, k_max 60); trained with ceil(k_over x K-hat) prototypes (K train), final assignment with K-hat re-estimated on the trained train z (k_max 60; K); methods with `readout: frozen` keep the frozen-feature K-hat (k-means on the trained train z) (fine labels are otherwise used for evaluation only).
Provenance: summary written at git `ba1a68ae3c6a2b5f3864cbbee3a9ff46207d4421-dirty` from `configs/ksub_maskcon_new_a2f_test.yaml`; training git ['9dc8290ade267614abc3782ced6fbf83d37529f1'], R1-R5 git ['0ae4344c33605dab829e53ce12d43623cdb0eec7', 'a8001d111a5ee45618727d3e14aab1ed31f09501', 'a8001d111a5ee45618727d3e14aab1ed31f09501-dirty'];
seeds [0, 1, 2]; dataset manifest `053a42cff21ab0f03c69b2c250be3e71672b9ba87740686f3e78d7fd75912fea`. **211 conflicting images ({'train': 98, 'val': 12, 'test': 101}) are excluded from every split**
(the `maskcon_new` exclusion list, configs/labels.yaml). Per-run R1-R5 (with CIs): `<run>_256/`; per seed: `summary.csv`.

Mean ± std over seeds of macro means over coarse classes. kNN coarse / probe coarse = R1 kNN@20 / linear probe; Recall@1 / fine probe = R2 within class; ACC / NMI oracle K = R2 k-means with K_c on z (per-class
PCA-50); ACC / NMI K-hat (R2) = R2's own label-free k-means (silhouette K-hat, k_max 25; not the run's readout); d0/d1, d1/d2 = R3; var ratio = R4; ARI boot = R5; ACC own = Hungarian ACC of the model's own assignment argmax_g r_ig (frozen:
nearest k-means centroid of the train features), with the run's own K; K err = mean |K - K_c| over classes; K (per class) = mean over seeds. Classes with K_c = 1 are left out of the clustering columns.

| run    | kNN coarse    | probe coarse   | Recall@1      | fine probe    | ACC oracle K   | NMI oracle K   | ACC K-hat (R2)   | NMI K-hat (R2)   | d0/d1         | d1/d2         | var ratio     | ARI boot      | ACC own       | K err         |
|:-------|:--------------|:---------------|:--------------|:--------------|:---------------|:---------------|:-----------------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| frozen | 0.944 ± 0.000 | 0.973 ± 0.000  | 0.935 ± 0.000 | 0.950 ± 0.000 | 0.800 ± 0.000  | 0.886 ± 0.000  | 0.660 ± 0.000    | 0.848 ± 0.000    | 0.415 ± 0.000 | 0.877 ± 0.000 | 0.429 ± 0.000 | 0.874 ± 0.000 | 0.719 ± 0.034 | 5.417 ± 0.191 |
| a2f    | 0.974 ± 0.001 | 0.976 ± 0.001  | 0.929 ± 0.005 | 0.947 ± 0.001 | 0.810 ± 0.026  | 0.872 ± 0.013  | 0.679 ± 0.046    | 0.858 ± 0.011    | 0.449 ± 0.009 | 0.922 ± 0.008 | 0.462 ± 0.009 | 0.890 ± 0.022 | 0.713 ± 0.042 | 5.417 ± 0.191 |

## Per class (mean over seeds; all metrics: `per_class.csv`)

| coarse_name   |   K_c |   n_test |   frozen ACC oracle K |   a2f ACC oracle K |   frozen ACC K-hat (R2) |   a2f ACC K-hat (R2) |   frozen ACC own |   a2f ACC own |   frozen K |   a2f K |   frozen K train |   a2f K train |
|:--------------|------:|---------:|----------------------:|-------------------:|------------------------:|---------------------:|-----------------:|--------------:|-----------:|--------:|-----------------:|--------------:|
| Cab           |    18 |      744 |                 0.718 |              0.657 |                   0.235 |                0.569 |            0.358 |         0.345 |      6.667 |   6.667 |            6.667 |        13.333 |
| Sedan         |    50 |     2026 |                 0.732 |              0.775 |                   0.494 |                0.479 |            0.723 |         0.762 |     47.333 |  47.333 |           47.333 |        94.667 |
| SUV           |    36 |     1488 |                 0.821 |              0.894 |                   0.66  |                0.629 |            0.842 |         0.883 |     36.333 |  36.333 |           36.333 |        72.667 |
| Convertible   |    30 |     1176 |                 0.838 |              0.839 |                   0.73  |                0.69  |            0.778 |         0.788 |     34     |  34     |           34     |        68     |
| Coupe         |    29 |     1167 |                 0.767 |              0.829 |                   0.743 |                0.806 |            0.736 |         0.762 |     38.333 |  38.333 |           38.333 |        76.667 |
| Hatchback     |    14 |      571 |                 0.993 |              0.987 |                   0.869 |                0.951 |            0.799 |         0.768 |     22     |  22     |           22     |        44     |
| Wagon         |     6 |      241 |                 0.846 |              0.791 |                   0.822 |                0.627 |            0.83  |         0.732 |      5     |   5     |            5     |        10     |
| Van           |    13 |      527 |                 0.683 |              0.708 |                   0.729 |                0.682 |            0.686 |         0.665 |     11     |  11     |           11     |        22     |
