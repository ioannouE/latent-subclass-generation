# ksub (known-K subclass baseline): maskcon_new, frozen dinov3_large, val

**K unknown**: every run uses a label-free K-hat per coarse class, estimated per seed on the frozen train features (k_max 60); trained with ceil(k_over x K-hat) prototypes (K train), final assignment with K-hat re-estimated on the trained train z (k_max 25; K) (fine labels are otherwise used for evaluation only).
Provenance: summary written at git `c992ad82780eeece9c596e863a9c089e0737a51c-dirty` from `configs/ksub_maskcon_new_oversplit.yaml`; training git ['5a16be42c9c9d8742351a6646ee70e9d3f1dd63a-dirty', 'cebd55e363086b7e8a032e2a88dff732edba540e-dirty'], R1-R5 git ['c992ad82780eeece9c596e863a9c089e0737a51c-dirty'];
seeds [0, 1, 2]; dataset manifest `053a42cff21ab0f03c69b2c250be3e71672b9ba87740686f3e78d7fd75912fea`. **211 conflicting images ({'train': 98, 'val': 12, 'test': 101}) are excluded from every split**
(the `maskcon_new` exclusion list, configs/labels.yaml). Per-run R1-R5 (with CIs): `<run>_256/`; per seed: `summary.csv`.

Mean ± std over seeds of macro means over coarse classes. kNN coarse / probe coarse = R1 kNN@20 / linear probe; ACC / NMI oracle K = R2 k-means with K_c on z (per-class
PCA-50); d0/d1, d1/d2 = R3; var ratio = R4; ARI boot = R5; ACC own = Hungarian ACC of the model's own assignment argmax_g r_ig (frozen:
nearest k-means centroid of the train features), with the run's own K; K err = mean |K - K_c| over classes; K (per class) = mean over seeds. Classes with K_c = 1 are left out of the clustering columns.

| run    | kNN coarse    | probe coarse   | ACC oracle K   | NMI oracle K   | d0/d1         | d1/d2         | var ratio     | ARI boot      | ACC own       | K err         |
|:-------|:--------------|:---------------|:---------------|:---------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| frozen | 0.954 ± 0.000 | 0.974 ± 0.000  | 0.810 ± 0.000  | 0.910 ± 0.000  | 0.409 ± 0.000 | 0.880 ± 0.000 | 0.421 ± 0.000 | 0.772 ± 0.000 | 0.687 ± 0.031 | 8.750 ± 0.696 |
| a1     | 0.961 ± 0.005 | 0.958 ± 0.006  | 0.799 ± 0.016  | 0.896 ± 0.011  | 0.484 ± 0.010 | 0.924 ± 0.007 | 0.494 ± 0.010 | 0.750 ± 0.034 | 0.674 ± 0.025 | 8.583 ± 0.629 |
| a15    | 0.960 ± 0.003 | 0.961 ± 0.008  | 0.810 ± 0.027  | 0.892 ± 0.012  | 0.469 ± 0.010 | 0.926 ± 0.005 | 0.479 ± 0.010 | 0.747 ± 0.015 | 0.674 ± 0.044 | 9.042 ± 1.252 |
| a2     | 0.958 ± 0.001 | 0.967 ± 0.001  | 0.821 ± 0.018  | 0.903 ± 0.012  | 0.458 ± 0.011 | 0.923 ± 0.008 | 0.467 ± 0.010 | 0.756 ± 0.027 | 0.670 ± 0.020 | 9.417 ± 0.072 |

## Per class (mean over seeds; all metrics: `per_class.csv`)

| coarse_name   |   K_c |   n_test |   frozen ACC oracle K |   a1 ACC oracle K |   a15 ACC oracle K |   a2 ACC oracle K |   frozen ACC own |   a1 ACC own |   a15 ACC own |   a2 ACC own |   frozen K |   a1 K |   a15 K |   a2 K |   frozen K train |   a1 K train |   a15 K train |   a2 K train |
|:--------------|------:|---------:|----------------------:|------------------:|-------------------:|------------------:|-----------------:|-------------:|--------------:|-------------:|-----------:|-------:|--------:|-------:|-----------------:|-------------:|--------------:|-------------:|
| Cab           |    18 |       75 |                 0.693 |             0.547 |              0.604 |             0.649 |            0.364 |        0.356 |         0.471 |        0.56  |      6.667 |  6.333 |   9     | 12.667 |            6.667 |        6.667 |        10     |       13.333 |
| Sedan         |    50 |      205 |                 0.761 |             0.782 |              0.803 |             0.824 |            0.481 |        0.481 |         0.47  |        0.489 |     23.333 | 23.667 |  23.333 | 24.333 |           47.333 |       47.333 |        71.333 |       94.667 |
| SUV           |    36 |      149 |                 0.886 |             0.888 |              0.884 |             0.881 |            0.7   |        0.669 |         0.647 |        0.667 |     25     | 24     |  23.667 | 24     |           36.333 |       36.333 |        54.667 |       72.667 |
| Convertible   |    30 |      123 |                 0.764 |             0.772 |              0.789 |             0.791 |            0.721 |        0.713 |         0.734 |        0.756 |     25     | 25     |  24     | 24.667 |           34     |       34     |        51.333 |       68     |
| Coupe         |    29 |      117 |                 0.821 |             0.809 |              0.855 |             0.863 |            0.752 |        0.744 |         0.764 |        0.815 |     24     | 23.333 |  24.333 | 25     |           38.333 |       38.333 |        57.667 |       76.667 |
| Hatchback     |    14 |       57 |                 0.982 |             0.982 |              0.994 |             0.988 |            0.901 |        0.86  |         0.836 |        0.807 |     22     | 19     |  23.667 | 24.667 |           22     |       22     |        33     |       44     |
| Wagon         |     6 |       24 |                 0.833 |             0.875 |              0.806 |             0.806 |            0.875 |        0.833 |         0.736 |        0.569 |      5     |  5     |   8     | 10     |            5     |        5     |         8     |       10     |
| Van           |    13 |       53 |                 0.736 |             0.736 |              0.748 |             0.767 |            0.704 |        0.736 |         0.736 |        0.698 |     11     | 11     |  15     | 18.667 |           11     |       11     |        16.667 |       22     |
