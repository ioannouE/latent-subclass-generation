# ksub (known-K subclass baseline): maskcon_new, frozen dinov3_large, val

**K unknown**: every run uses a label-free K-hat per coarse class, estimated per seed on the frozen train features (estimate_k {'criterion': 'chain', 'pcs': None, 't': 8}, k_max 150); trained with ceil(k_over x K-hat) prototypes (K train), final assignment with K-hat re-estimated on the trained train z (k_max 60; K); methods with `readout: frozen` keep the frozen-feature K-hat (k-means on the trained train z) (fine labels are otherwise used for evaluation only).
Provenance: summary written at git `686ad11f0472daf204e3e6f54d78b08270de8377-dirty` from `configs/ksub_maskcon_new_chain.yaml`; training git ['686ad11f0472daf204e3e6f54d78b08270de8377-dirty'], R1-R5 git ['686ad11f0472daf204e3e6f54d78b08270de8377-dirty'];
seeds [0, 1, 2]; dataset manifest `053a42cff21ab0f03c69b2c250be3e71672b9ba87740686f3e78d7fd75912fea`. **211 conflicting images ({'train': 98, 'val': 12, 'test': 101}) are excluded from every split**
(the `maskcon_new` exclusion list, configs/labels.yaml). Per-run R1-R5 (with CIs): `<run>_256/`; per seed: `summary.csv`.

Mean ± std over seeds of macro means over coarse classes. kNN coarse / probe coarse = R1 kNN@20 / linear probe; Recall@1 / fine probe = R2 within class; ACC / NMI oracle K = R2 k-means with K_c on z (per-class
PCA-50); ACC / NMI K-hat (R2) = R2's own label-free k-means (silhouette K-hat, k_max 25; not the run's readout); d0/d1, d1/d2 = R3; var ratio = R4; ARI boot = R5; ACC own = Hungarian ACC of the model's own assignment argmax_g r_ig (frozen:
nearest k-means centroid of the train features), with the run's own K; K err = mean |K - K_c| over classes; K (per class) = mean over seeds. Classes with K_c = 1 are left out of the clustering columns.

| run    | kNN coarse    | probe coarse   | Recall@1      | fine probe    | ACC oracle K   | NMI oracle K   | ACC K-hat (R2)   | NMI K-hat (R2)   | d0/d1         | d1/d2         | var ratio     | ARI boot      | ACC own       | K err         |
|:-------|:--------------|:---------------|:--------------|:--------------|:---------------|:---------------|:-----------------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| frozen | 0.954 ± 0.000 | 0.974 ± 0.000  | 0.846 ± 0.000 | 0.951 ± 0.000 | 0.810 ± 0.000  | 0.910 ± 0.000  | 0.686 ± 0.000    | 0.868 ± 0.000    | 0.409 ± 0.000 | 0.880 ± 0.000 | 0.421 ± 0.000 | 0.772 ± 0.000 | 0.811 ± 0.008 | 1.417 ± 0.260 |
| a2f    | 0.957 ± 0.002 | 0.968 ± 0.002  | 0.846 ± 0.012 | 0.939 ± 0.005 | 0.845 ± 0.020  | 0.914 ± 0.021  | 0.716 ± 0.015    | 0.889 ± 0.012    | 0.444 ± 0.005 | 0.931 ± 0.001 | 0.455 ± 0.005 | 0.763 ± 0.028 | 0.836 ± 0.011 | 2.333 ± 0.072 |

## Per class (mean over seeds; all metrics: `per_class.csv`)

| coarse_name   |   K_c |   n_test |   frozen ACC oracle K |   a2f ACC oracle K |   frozen ACC K-hat (R2) |   a2f ACC K-hat (R2) |   frozen ACC own |   a2f ACC own |   frozen K |   a2f K |   frozen K train |   a2f K train |
|:--------------|------:|---------:|----------------------:|-------------------:|------------------------:|---------------------:|-----------------:|--------------:|-----------:|--------:|-----------------:|--------------:|
| Cab           |    18 |       75 |                 0.693 |              0.773 |                   0.24  |                0.716 |            0.716 |         0.773 |     18     |  17.667 |           17.667 |        35.333 |
| Sedan         |    50 |      205 |                 0.761 |              0.803 |                   0.459 |                0.441 |            0.759 |         0.836 |     49     |  55.333 |           55.333 |       110.667 |
| SUV           |    36 |      149 |                 0.886 |              0.89  |                   0.705 |                0.711 |            0.852 |         0.908 |     38.667 |  39.667 |           39.667 |        79.333 |
| Convertible   |    30 |      123 |                 0.764 |              0.84  |                   0.748 |                0.767 |            0.797 |         0.808 |     32.333 |  34     |           34     |        68     |
| Coupe         |    29 |      117 |                 0.821 |              0.866 |                   0.744 |                0.792 |            0.806 |         0.826 |     30.667 |  31     |           31     |        62     |
| Hatchback     |    14 |       57 |                 0.982 |              0.965 |                   0.982 |                0.93  |            0.947 |         0.942 |     17     |  17     |           17     |        34     |
| Wagon         |     6 |       24 |                 0.833 |              0.819 |                   0.875 |                0.625 |            0.875 |         0.806 |      6     |   6     |            6     |        12     |
| Van           |    13 |       53 |                 0.736 |              0.799 |                   0.736 |                0.748 |            0.736 |         0.792 |     12.333 |  12.667 |           12.667 |        25.333 |
