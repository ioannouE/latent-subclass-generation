# ksub (known-K subclass baseline): maskcon_new, frozen dinov3_large, test

**K unknown**: every run uses a label-free K-hat per coarse class, estimated per seed on the frozen train features (estimate_k {'criterion': 'pooled'}, k_max 60); trained with ceil(k_over x K-hat) prototypes (K train), final assignment with K-hat re-estimated on the trained train z (k_max 60; K); methods with `readout: frozen` keep the frozen-feature K-hat (k-means on the trained train z) (fine labels are otherwise used for evaluation only).
Provenance: summary written at git `f3288e17fd220152df12d7c54627ed86d90737fb-dirty` from `configs/ksub_maskcon_new_pool.yaml`; training git ['2d9957555eccb5480d1e3c0218646d7faa7b9072-dirty'], R1-R5 git ['f3288e17fd220152df12d7c54627ed86d90737fb-dirty'];
seeds [0, 1, 2]; dataset manifest `053a42cff21ab0f03c69b2c250be3e71672b9ba87740686f3e78d7fd75912fea`. **211 conflicting images ({'train': 98, 'val': 12, 'test': 101}) are excluded from every split**
(the `maskcon_new` exclusion list, configs/labels.yaml). Per-run R1-R5 (with CIs): `<run>_256/`; per seed: `summary.csv`.

Mean ± std over seeds of macro means over coarse classes. kNN coarse / probe coarse = R1 kNN@20 / linear probe; Recall@1 / fine probe = R2 within class; ACC / NMI oracle K = R2 k-means with K_c on z (per-class
PCA-50); ACC / NMI K-hat (R2) = R2's own label-free k-means (silhouette K-hat, k_max 60; not the run's readout); d0/d1, d1/d2 = R3; var ratio = R4; ARI boot = R5; ACC own = Hungarian ACC of the model's own assignment argmax_g r_ig (frozen:
nearest k-means centroid of the train features), with the run's own K; K err = mean |K - K_c| over classes; K (per class) = mean over seeds. Classes with K_c = 1 are left out of the clustering columns.

| run    | kNN coarse    | probe coarse   | Recall@1      | fine probe    | ACC oracle K   | NMI oracle K   | ACC K-hat (R2)   | NMI K-hat (R2)   | d0/d1         | d1/d2         | var ratio     | ARI boot      | ACC own       | K err         |
|:-------|:--------------|:---------------|:--------------|:--------------|:---------------|:---------------|:-----------------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| frozen | 0.944 ± 0.000 | 0.973 ± 0.000  | 0.935 ± 0.000 | 0.950 ± 0.000 | 0.800 ± 0.000  | 0.886 ± 0.000  | 0.711 ± 0.000    | 0.860 ± 0.000    | 0.415 ± 0.000 | 0.877 ± 0.000 | 0.429 ± 0.000 | 0.874 ± 0.000 | 0.790 ± 0.006 | 0.750 ± 0.661 |
| a2f    | 0.971 ± 0.002 | 0.976 ± 0.002  | 0.931 ± 0.002 | 0.947 ± 0.000 | 0.834 ± 0.019  | 0.891 ± 0.009  | 0.754 ± 0.018    | 0.874 ± 0.007    | 0.444 ± 0.003 | 0.933 ± 0.002 | 0.457 ± 0.003 | 0.926 ± 0.005 | 0.816 ± 0.014 | 0.750 ± 0.661 |

## Per class (mean over seeds; all metrics: `per_class.csv`)

| coarse_name   |   K_c |   n_test |   frozen ACC oracle K |   a2f ACC oracle K |   frozen ACC K-hat (R2) |   a2f ACC K-hat (R2) |   frozen ACC own |   a2f ACC own |   frozen K |   a2f K |   frozen K train |   a2f K train |
|:--------------|------:|---------:|----------------------:|-------------------:|------------------------:|---------------------:|-----------------:|--------------:|-----------:|--------:|-----------------:|--------------:|
| Cab           |    18 |      744 |                 0.718 |              0.791 |                   0.235 |                0.72  |            0.706 |         0.785 |     17.667 |  17.667 |           17.667 |        35.333 |
| Sedan         |    50 |     2026 |                 0.732 |              0.811 |                   0.706 |                0.615 |            0.727 |         0.771 |     48.667 |  48.667 |           48.667 |        97.333 |
| SUV           |    36 |     1488 |                 0.821 |              0.891 |                   0.819 |                0.897 |            0.865 |         0.874 |     36     |  36     |           36     |        72     |
| Convertible   |    30 |     1176 |                 0.838 |              0.843 |                   0.773 |                0.813 |            0.775 |         0.792 |     28     |  28     |           28     |        56     |
| Coupe         |    29 |     1167 |                 0.767 |              0.807 |                   0.733 |                0.805 |            0.771 |         0.805 |     28     |  28     |           28     |        56     |
| Hatchback     |    14 |      571 |                 0.993 |              0.992 |                   0.869 |                0.915 |            0.93  |         0.964 |     13.667 |  13.667 |           13.667 |        27.333 |
| Wagon         |     6 |      241 |                 0.846 |              0.813 |                   0.822 |                0.581 |            0.837 |         0.804 |      6     |   6     |            6     |        12     |
| Van           |    13 |      527 |                 0.683 |              0.722 |                   0.729 |                0.688 |            0.708 |         0.734 |     12.667 |  12.667 |           12.667 |        25.333 |
