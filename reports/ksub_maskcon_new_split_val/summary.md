# ksub (known-K subclass baseline): maskcon_new, frozen dinov3_large, val

**K unknown**: every run uses a label-free K-hat per coarse class, estimated per seed on the frozen train features (estimate_k {'criterion': 'split'}, k_max 60); trained with ceil(k_over x K-hat) prototypes (K train), final assignment with K-hat re-estimated on the trained train z (k_max 60; K); methods with `readout: frozen` keep the frozen-feature K-hat (k-means on the trained train z) (fine labels are otherwise used for evaluation only).
Provenance: summary written at git `2db938fd76d2fbd331460e298ccf38260a4c0df9-dirty` from `configs/ksub_maskcon_new_split.yaml`; training git ['2db938fd76d2fbd331460e298ccf38260a4c0df9-dirty', 'f700f93440672efecbdaa1c1ac6a888dc0c92e58-dirty'], R1-R5 git ['2db938fd76d2fbd331460e298ccf38260a4c0df9-dirty'];
seeds [0, 1, 2]; dataset manifest `053a42cff21ab0f03c69b2c250be3e71672b9ba87740686f3e78d7fd75912fea`. **211 conflicting images ({'train': 98, 'val': 12, 'test': 101}) are excluded from every split**
(the `maskcon_new` exclusion list, configs/labels.yaml). Per-run R1-R5 (with CIs): `<run>_256/`; per seed: `summary.csv`.

Mean ± std over seeds of macro means over coarse classes. kNN coarse / probe coarse = R1 kNN@20 / linear probe; Recall@1 / fine probe = R2 within class; ACC / NMI oracle K = R2 k-means with K_c on z (per-class
PCA-50); ACC / NMI K-hat (R2) = R2's own label-free k-means (silhouette K-hat, k_max 25; not the run's readout); d0/d1, d1/d2 = R3; var ratio = R4; ARI boot = R5; ACC own = Hungarian ACC of the model's own assignment argmax_g r_ig (frozen:
nearest k-means centroid of the train features), with the run's own K; K err = mean |K - K_c| over classes; K (per class) = mean over seeds. Classes with K_c = 1 are left out of the clustering columns.

| run    | kNN coarse    | probe coarse   | Recall@1      | fine probe    | ACC oracle K   | NMI oracle K   | ACC K-hat (R2)   | NMI K-hat (R2)   | d0/d1         | d1/d2         | var ratio     | ARI boot      | ACC own       | K err         |
|:-------|:--------------|:---------------|:--------------|:--------------|:---------------|:---------------|:-----------------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| frozen | 0.954 ± 0.000 | 0.974 ± 0.000  | 0.846 ± 0.000 | 0.951 ± 0.000 | 0.810 ± 0.000  | 0.910 ± 0.000  | 0.686 ± 0.000    | 0.868 ± 0.000    | 0.409 ± 0.000 | 0.880 ± 0.000 | 0.421 ± 0.000 | 0.772 ± 0.000 | 0.806 ± 0.008 | 1.667 ± 0.688 |
| a2f    | 0.959 ± 0.001 | 0.966 ± 0.003  | 0.854 ± 0.005 | 0.943 ± 0.002 | 0.829 ± 0.005  | 0.900 ± 0.003  | 0.722 ± 0.011    | 0.884 ± 0.008    | 0.455 ± 0.004 | 0.932 ± 0.001 | 0.464 ± 0.003 | 0.756 ± 0.007 | 0.795 ± 0.021 | 1.667 ± 0.688 |

## Per class (mean over seeds; all metrics: `per_class.csv`)

| coarse_name   |   K_c |   n_test |   frozen ACC oracle K |   a2f ACC oracle K |   frozen ACC K-hat (R2) |   a2f ACC K-hat (R2) |   frozen ACC own |   a2f ACC own |   frozen K |   a2f K |   frozen K train |   a2f K train |
|:--------------|------:|---------:|----------------------:|-------------------:|------------------------:|---------------------:|-----------------:|--------------:|-----------:|--------:|-----------------:|--------------:|
| Cab           |    18 |       75 |                 0.693 |              0.769 |                   0.24  |                0.76  |            0.64  |         0.64  |     13.333 |  13.333 |           13.333 |        26.667 |
| Sedan         |    50 |      205 |                 0.761 |              0.811 |                   0.459 |                0.442 |            0.763 |         0.767 |     47.333 |  47.333 |           47.333 |        94.667 |
| SUV           |    36 |      149 |                 0.886 |              0.888 |                   0.705 |                0.7   |            0.877 |         0.897 |     37     |  37     |           37     |        74     |
| Convertible   |    30 |      123 |                 0.764 |              0.789 |                   0.748 |                0.713 |            0.797 |         0.791 |     30     |  30     |           30     |        60     |
| Coupe         |    29 |      117 |                 0.821 |              0.86  |                   0.744 |                0.823 |            0.781 |         0.86  |     31     |  31     |           31     |        62     |
| Hatchback     |    14 |       57 |                 0.982 |              0.994 |                   0.982 |                0.959 |            0.977 |         0.965 |     15.333 |  15.333 |           15.333 |        30.667 |
| Wagon         |     6 |       24 |                 0.833 |              0.764 |                   0.875 |                0.625 |            0.875 |         0.708 |      6     |   6     |            6     |        12     |
| Van           |    13 |       53 |                 0.736 |              0.755 |                   0.736 |                0.755 |            0.742 |         0.73  |     12     |  12     |           12     |        24     |
