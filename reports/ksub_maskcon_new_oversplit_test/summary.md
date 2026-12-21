# ksub (known-K subclass baseline): maskcon_new, frozen dinov3_large, test

**K unknown**: every run uses a label-free K-hat per coarse class, estimated per seed on the frozen train features (estimate_k silhouette, k_max 60); trained with ceil(k_over x K-hat) prototypes (K train), final assignment with K-hat re-estimated on the trained train z (k_max 25; K) (fine labels are otherwise used for evaluation only).
Provenance: summary written at git `5dc9576e3231fb45a6e5108f6151d1b8f52b1a98-dirty` from `configs/ksub_maskcon_new_oversplit_test.yaml`; training git ['5a16be42c9c9d8742351a6646ee70e9d3f1dd63a-dirty', 'cebd55e363086b7e8a032e2a88dff732edba540e-dirty'], R1-R5 git ['f3288e17fd220152df12d7c54627ed86d90737fb-dirty'];
seeds [0, 1, 2]; dataset manifest `053a42cff21ab0f03c69b2c250be3e71672b9ba87740686f3e78d7fd75912fea`. **211 conflicting images ({'train': 98, 'val': 12, 'test': 101}) are excluded from every split**
(the `maskcon_new` exclusion list, configs/labels.yaml). Per-run R1-R5 (with CIs): `<run>_256/`; per seed: `summary.csv`.

Mean ± std over seeds of macro means over coarse classes. kNN coarse / probe coarse = R1 kNN@20 / linear probe; Recall@1 / fine probe = R2 within class; ACC / NMI oracle K = R2 k-means with K_c on z (per-class
PCA-50); ACC / NMI K-hat (R2) = R2's own label-free k-means (silhouette K-hat, k_max 60; not the run's readout); d0/d1, d1/d2 = R3; var ratio = R4; ARI boot = R5; ACC own = Hungarian ACC of the model's own assignment argmax_g r_ig (frozen:
nearest k-means centroid of the train features), with the run's own K; K err = mean |K - K_c| over classes; K (per class) = mean over seeds. Classes with K_c = 1 are left out of the clustering columns.

| run    | kNN coarse    | probe coarse   | Recall@1      | fine probe    | ACC oracle K   | NMI oracle K   | ACC K-hat (R2)   | NMI K-hat (R2)   | d0/d1         | d1/d2         | var ratio     | ARI boot      | ACC own       | K err         |
|:-------|:--------------|:---------------|:--------------|:--------------|:---------------|:---------------|:-----------------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| frozen | 0.944 ± 0.000 | 0.973 ± 0.000  | 0.935 ± 0.000 | 0.950 ± 0.000 | 0.800 ± 0.000  | 0.886 ± 0.000  | 0.711 ± 0.000    | 0.860 ± 0.000    | 0.415 ± 0.000 | 0.877 ± 0.000 | 0.429 ± 0.000 | 0.874 ± 0.000 | 0.659 ± 0.034 | 8.750 ± 0.696 |
| a1     | 0.976 ± 0.002 | 0.972 ± 0.002  | 0.926 ± 0.002 | 0.945 ± 0.001 | 0.773 ± 0.026  | 0.865 ± 0.016  | 0.725 ± 0.032    | 0.867 ± 0.014    | 0.479 ± 0.008 | 0.921 ± 0.008 | 0.492 ± 0.008 | 0.877 ± 0.032 | 0.657 ± 0.029 | 8.583 ± 0.629 |

## Per class (mean over seeds; all metrics: `per_class.csv`)

| coarse_name   |   K_c |   n_test |   frozen ACC oracle K |   a1 ACC oracle K |   frozen ACC K-hat (R2) |   a1 ACC K-hat (R2) |   frozen ACC own |   a1 ACC own |   frozen K |   a1 K |   frozen K train |   a1 K train |
|:--------------|------:|---------:|----------------------:|------------------:|------------------------:|--------------------:|-----------------:|-------------:|-----------:|-------:|-----------------:|-------------:|
| Cab           |    18 |      744 |                 0.718 |             0.528 |                   0.235 |               0.344 |            0.358 |        0.344 |      6.667 |  6.333 |            6.667 |        6.667 |
| Sedan         |    50 |     2026 |                 0.732 |             0.769 |                   0.706 |               0.644 |            0.47  |        0.472 |     23.333 | 23.667 |           47.333 |       47.333 |
| SUV           |    36 |     1488 |                 0.821 |             0.89  |                   0.819 |               0.836 |            0.675 |        0.645 |     25     | 24     |           36.333 |       36.333 |
| Convertible   |    30 |     1176 |                 0.838 |             0.788 |                   0.773 |               0.786 |            0.715 |        0.716 |     25     | 25     |           34     |       34     |
| Coupe         |    29 |     1167 |                 0.767 |             0.761 |                   0.733 |               0.774 |            0.738 |        0.722 |     24     | 23.333 |           38.333 |       38.333 |
| Hatchback     |    14 |      571 |                 0.993 |             0.963 |                   0.869 |               0.892 |            0.799 |        0.804 |     22     | 19     |           22     |       22     |
| Wagon         |     6 |      241 |                 0.846 |             0.804 |                   0.822 |               0.84  |            0.83  |        0.838 |      5     |  5     |            5     |        5     |
| Van           |    13 |      527 |                 0.683 |             0.681 |                   0.729 |               0.684 |            0.686 |        0.712 |     11     | 11     |           11     |       11     |
