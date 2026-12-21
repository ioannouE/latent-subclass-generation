# ksub (known-K subclass baseline): maskcon_new, frozen dinov3_large, test

**K unknown**: every run uses a label-free K-hat per coarse class, estimated per seed on the frozen train features (estimate_k silhouette, k_max 60); trained with ceil(k_over x K-hat) prototypes (K train), final assignment with K-hat re-estimated on the trained train z (k_max 60; K) (fine labels are otherwise used for evaluation only).
Provenance: summary written at git `5dc9576e3231fb45a6e5108f6151d1b8f52b1a98-dirty` from `configs/ksub_maskcon_new_kest_test.yaml`; training git ['be67263f63f1e07c41f00580da26e826aee32598-dirty'], R1-R5 git ['f3288e17fd220152df12d7c54627ed86d90737fb-dirty'];
seeds [0, 1, 2]; dataset manifest `053a42cff21ab0f03c69b2c250be3e71672b9ba87740686f3e78d7fd75912fea`. **211 conflicting images ({'train': 98, 'val': 12, 'test': 101}) are excluded from every split**
(the `maskcon_new` exclusion list, configs/labels.yaml). Per-run R1-R5 (with CIs): `<run>_256/`; per seed: `summary.csv`.

Mean ± std over seeds of macro means over coarse classes. kNN coarse / probe coarse = R1 kNN@20 / linear probe; Recall@1 / fine probe = R2 within class; ACC / NMI oracle K = R2 k-means with K_c on z (per-class
PCA-50); ACC / NMI K-hat (R2) = R2's own label-free k-means (silhouette K-hat, k_max 60; not the run's readout); d0/d1, d1/d2 = R3; var ratio = R4; ARI boot = R5; ACC own = Hungarian ACC of the model's own assignment argmax_g r_ig (frozen:
nearest k-means centroid of the train features), with the run's own K; K err = mean |K - K_c| over classes; K (per class) = mean over seeds. Classes with K_c = 1 are left out of the clustering columns.

| run    | kNN coarse    | probe coarse   | Recall@1      | fine probe    | ACC oracle K   | NMI oracle K   | ACC K-hat (R2)   | NMI K-hat (R2)   | d0/d1         | d1/d2         | var ratio     | ARI boot      | ACC own       | K err         |
|:-------|:--------------|:---------------|:--------------|:--------------|:---------------|:---------------|:-----------------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| frozen | 0.944 ± 0.000 | 0.973 ± 0.000  | 0.935 ± 0.000 | 0.950 ± 0.000 | 0.800 ± 0.000  | 0.886 ± 0.000  | 0.711 ± 0.000    | 0.860 ± 0.000    | 0.415 ± 0.000 | 0.877 ± 0.000 | 0.429 ± 0.000 | 0.874 ± 0.000 | 0.719 ± 0.034 | 5.417 ± 0.191 |
| a1     | 0.976 ± 0.002 | 0.970 ± 0.001  | 0.924 ± 0.001 | 0.944 ± 0.002 | 0.774 ± 0.017  | 0.863 ± 0.011  | 0.716 ± 0.031    | 0.865 ± 0.011    | 0.478 ± 0.009 | 0.920 ± 0.007 | 0.492 ± 0.009 | 0.873 ± 0.037 | 0.715 ± 0.032 | 5.583 ± 1.377 |

## Per class (mean over seeds; all metrics: `per_class.csv`)

| coarse_name   |   K_c |   n_test |   frozen ACC oracle K |   a1 ACC oracle K |   frozen ACC K-hat (R2) |   a1 ACC K-hat (R2) |   frozen ACC own |   a1 ACC own |   frozen K |   a1 K |   frozen K train |   a1 K train |
|:--------------|------:|---------:|----------------------:|------------------:|------------------------:|--------------------:|-----------------:|-------------:|-----------:|-------:|-----------------:|-------------:|
| Cab           |    18 |      744 |                 0.718 |             0.509 |                   0.235 |               0.358 |            0.358 |        0.358 |      6.667 |  6.667 |            6.667 |        6.667 |
| Sedan         |    50 |     2026 |                 0.732 |             0.759 |                   0.706 |               0.548 |            0.723 |        0.613 |     47.333 | 33.333 |           47.333 |       47.333 |
| SUV           |    36 |     1488 |                 0.821 |             0.888 |                   0.819 |               0.834 |            0.842 |        0.826 |     36.333 | 33.333 |           36.333 |       36.333 |
| Convertible   |    30 |     1176 |                 0.838 |             0.817 |                   0.773 |               0.793 |            0.778 |        0.777 |     34     | 28     |           34     |       34     |
| Coupe         |    29 |     1167 |                 0.767 |             0.75  |                   0.733 |               0.759 |            0.736 |        0.765 |     38.333 | 28.333 |           38.333 |       38.333 |
| Hatchback     |    14 |      571 |                 0.993 |             0.975 |                   0.869 |               0.908 |            0.799 |        0.821 |     22     | 19.667 |           22     |       22     |
| Wagon         |     6 |      241 |                 0.846 |             0.781 |                   0.822 |               0.841 |            0.83  |        0.84  |      5     |  5     |            5     |        5     |
| Van           |    13 |      527 |                 0.683 |             0.71  |                   0.729 |               0.684 |            0.686 |        0.718 |     11     | 11     |           11     |       11     |
