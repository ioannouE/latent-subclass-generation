# ksub (known-K subclass baseline): maskcon_new, frozen dinov3_large, test

**K unknown**: every run uses a label-free K-hat per coarse class, estimated per seed on the frozen train features (estimate_k {'criterion': 'chain', 'pcs': None, 't': 8}, k_max 150); trained with ceil(k_over x K-hat) prototypes (K train), final assignment with K-hat re-estimated on the trained train z (k_max 60; K); methods with `readout: frozen` keep the frozen-feature K-hat (k-means on the trained train z) (fine labels are otherwise used for evaluation only).
Provenance: summary written at git `686ad11f0472daf204e3e6f54d78b08270de8377-dirty` from `configs/ksub_maskcon_new_chain_test.yaml`; training git ['686ad11f0472daf204e3e6f54d78b08270de8377-dirty'], R1-R5 git ['686ad11f0472daf204e3e6f54d78b08270de8377-dirty'];
seeds [0, 1, 2]; dataset manifest `053a42cff21ab0f03c69b2c250be3e71672b9ba87740686f3e78d7fd75912fea`. **211 conflicting images ({'train': 98, 'val': 12, 'test': 101}) are excluded from every split**
(the `maskcon_new` exclusion list, configs/labels.yaml). Per-run R1-R5 (with CIs): `<run>_256/`; per seed: `summary.csv`.

Mean ± std over seeds of macro means over coarse classes. kNN coarse / probe coarse = R1 kNN@20 / linear probe; Recall@1 / fine probe = R2 within class; ACC / NMI oracle K = R2 k-means with K_c on z (per-class
PCA-50); ACC / NMI K-hat (R2) = R2's own label-free k-means (silhouette K-hat, k_max 25; not the run's readout); d0/d1, d1/d2 = R3; var ratio = R4; ARI boot = R5; ACC own = Hungarian ACC of the model's own assignment argmax_g r_ig (frozen:
nearest k-means centroid of the train features), with the run's own K; K err = mean |K - K_c| over classes; K (per class) = mean over seeds. Classes with K_c = 1 are left out of the clustering columns.

| run    | kNN coarse    | probe coarse   | Recall@1      | fine probe    | ACC oracle K   | NMI oracle K   | ACC K-hat (R2)   | NMI K-hat (R2)   | d0/d1         | d1/d2         | var ratio     | ARI boot      | ACC own       | K err         |
|:-------|:--------------|:---------------|:--------------|:--------------|:---------------|:---------------|:-----------------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| frozen | 0.944 ± 0.000 | 0.973 ± 0.000  | 0.935 ± 0.000 | 0.950 ± 0.000 | 0.800 ± 0.000  | 0.886 ± 0.000  | 0.660 ± 0.000    | 0.848 ± 0.000    | 0.415 ± 0.000 | 0.877 ± 0.000 | 0.429 ± 0.000 | 0.874 ± 0.000 | 0.788 ± 0.009 | 1.417 ± 0.260 |
| a2f    | 0.972 ± 0.001 | 0.975 ± 0.000  | 0.929 ± 0.003 | 0.947 ± 0.002 | 0.830 ± 0.007  | 0.887 ± 0.008  | 0.701 ± 0.010    | 0.859 ± 0.002    | 0.441 ± 0.003 | 0.928 ± 0.001 | 0.454 ± 0.003 | 0.916 ± 0.023 | 0.813 ± 0.007 | 2.333 ± 0.072 |

## Per class (mean over seeds; all metrics: `per_class.csv`)

| coarse_name   |   K_c |   n_test |   frozen ACC oracle K |   a2f ACC oracle K |   frozen ACC K-hat (R2) |   a2f ACC K-hat (R2) |   frozen ACC own |   a2f ACC own |   frozen K |   a2f K |   frozen K train |   a2f K train |
|:--------------|------:|---------:|----------------------:|-------------------:|------------------------:|---------------------:|-----------------:|--------------:|-----------:|--------:|-----------------:|--------------:|
| Cab           |    18 |      744 |                 0.718 |              0.779 |                   0.235 |                0.79  |            0.709 |         0.8   |     18     |  17.667 |           17.667 |        35.333 |
| Sedan         |    50 |     2026 |                 0.732 |              0.797 |                   0.494 |                0.429 |            0.733 |         0.797 |     49     |  55.333 |           55.333 |       110.667 |
| SUV           |    36 |     1488 |                 0.821 |              0.918 |                   0.66  |                0.674 |            0.846 |         0.901 |     38.667 |  39.667 |           39.667 |        79.333 |
| Convertible   |    30 |     1176 |                 0.838 |              0.849 |                   0.73  |                0.773 |            0.795 |         0.794 |     32.333 |  34     |           34     |        68     |
| Coupe         |    29 |     1167 |                 0.767 |              0.796 |                   0.743 |                0.758 |            0.765 |         0.784 |     30.667 |  31     |           31     |        62     |
| Hatchback     |    14 |      571 |                 0.993 |              0.994 |                   0.869 |                0.876 |            0.905 |         0.9   |     17     |  17     |           17     |        34     |
| Wagon         |     6 |      241 |                 0.846 |              0.768 |                   0.822 |                0.595 |            0.837 |         0.773 |      6     |   6     |            6     |        12     |
| Van           |    13 |      527 |                 0.683 |              0.738 |                   0.729 |                0.71  |            0.711 |         0.752 |     12.333 |  12.667 |           12.667 |        25.333 |
