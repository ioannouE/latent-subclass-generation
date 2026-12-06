# ksub (known-K subclass baseline): make, frozen dinov3_large, test

**K unknown**: every run uses a label-free K-hat per coarse class, estimated per seed on the frozen train features (k_max 60); trained with ceil(k_over x K-hat) prototypes (K train), final assignment with K-hat re-estimated on the trained train z (k_max 25; K) (fine labels are otherwise used for evaluation only).
Provenance: summary written at git `be67263f63f1e07c41f00580da26e826aee32598-dirty` from `configs/ksub_make_oversplit.yaml`; training git ['12b2a23712eecded1302f95bda5a40376376c2ec-dirty'], R1-R5 git ['be67263f63f1e07c41f00580da26e826aee32598-dirty'];
seeds [0, 1, 2]; dataset manifest `053a42cff21ab0f03c69b2c250be3e71672b9ba87740686f3e78d7fd75912fea`. **154 conflicting images ({'train': 59, 'val': 8, 'test': 87}) are excluded from every split**
(the `make` exclusion list, configs/labels.yaml). Per-run R1-R5 (with CIs): `<run>_256/`; per seed: `summary.csv`.

Mean ± std over seeds of macro means over coarse classes. kNN coarse / probe coarse = R1 kNN@20 / linear probe; ACC / NMI oracle K = R2 k-means with K_c on z (per-class
PCA-50); d0/d1, d1/d2 = R3; var ratio = R4; ARI boot = R5; ACC own = Hungarian ACC of the model's own assignment argmax_g r_ig (frozen:
nearest k-means centroid of the train features), with the run's own K; K err = mean |K - K_c| over classes; K (per class) = mean over seeds. Classes with K_c = 1 are left out of the clustering columns.

| run    | kNN coarse    | probe coarse   | ACC oracle K   | NMI oracle K   | d0/d1         | d1/d2         | var ratio     | ARI boot      | ACC own       | K err         |
|:-------|:--------------|:---------------|:---------------|:---------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| frozen | 0.973 ± 0.000 | 0.983 ± 0.000  | 0.782 ± 0.000  | 0.703 ± 0.000  | 0.570 ± 0.000 | 0.709 ± 0.000 | 0.635 ± 0.000 | 0.886 ± 0.000 | 0.706 ± 0.004 | 1.952 ± 0.066 |
| a1     | 0.971 ± 0.000 | 0.979 ± 0.001  | 0.760 ± 0.005  | 0.653 ± 0.013  | 0.671 ± 0.005 | 0.759 ± 0.004 | 0.723 ± 0.003 | 0.827 ± 0.011 | 0.709 ± 0.002 | 1.735 ± 0.054 |

## Per class (mean over seeds; all metrics: `per_class.csv`)

| coarse_name   |   K_c |   n_test |   frozen ACC oracle K |   a1 ACC oracle K |   frozen ACC own |   a1 ACC own |   frozen K |   a1 K |   frozen K train |   a1 K train |
|:--------------|------:|---------:|----------------------:|------------------:|-----------------:|-------------:|-----------:|-------:|-----------------:|-------------:|
| AM General    |     1 |       44 |               nan     |           nan     |          nan     |      nan     |      2     |  2     |            2     |        2     |
| Acura         |     6 |      235 |                 0.749 |             0.586 |            0.366 |        0.366 |      2     |  2     |            2     |        2     |
| Aston Martin  |     4 |      153 |                 0.497 |             0.386 |            0.301 |        0.305 |      2     |  2     |            2     |        2     |
| Audi          |    13 |      551 |                 0.508 |             0.42  |            0.221 |        0.221 |      2     |  2     |            2     |        2     |
| BMW           |    13 |      519 |                 0.609 |             0.661 |            0.608 |        0.645 |     20     | 13.333 |           23     |       23     |
| Bentley       |     5 |      232 |                 0.625 |             0.497 |            0.517 |        0.513 |      3     |  3     |            3     |        3     |
| Bugatti       |     2 |       70 |                 0.686 |             0.686 |            0.686 |        0.686 |      2     |  2     |            2     |        2     |
| Buick         |     4 |      154 |                 0.818 |             0.92  |            0.79  |        0.797 |      5     |  5     |            5     |        5     |
| Cadillac      |     3 |      127 |                 1     |             1     |            1     |        1     |      3     |  3     |            3     |        3     |
| Chevrolet     |    22 |      884 |                 0.655 |             0.673 |            0.654 |        0.631 |     20.333 | 16     |           22.667 |       22.667 |
| Chrysler      |     6 |      256 |                 0.992 |             0.996 |            0.992 |        0.996 |      6     |  6     |            6     |        6     |
| Daewoo        |     1 |       45 |               nan     |           nan     |          nan     |      nan     |      3     |  3     |            3     |        3     |
| Dodge         |    13 |      618 |                 0.806 |             0.822 |            0.761 |        0.782 |     12.333 | 11.667 |           12.333 |       12.333 |
| Eagle         |     1 |       46 |               nan     |           nan     |          nan     |      nan     |      2.333 |  2.333 |            2.333 |        2.333 |
| FIAT          |     2 |       60 |                 0.75  |             0.683 |            0.667 |        0.678 |      2     |  2     |            2     |        2     |
| Ferrari       |     4 |      159 |                 0.66  |             0.644 |            0.593 |        0.597 |      4.667 |  4.667 |            4.667 |        4.667 |
| Fisker        |     1 |       43 |               nan     |           nan     |          nan     |      nan     |      2     |  2     |            2     |        2     |
| Ford          |    11 |      513 |                 0.998 |             0.832 |            0.949 |        0.903 |     13.333 | 12.333 |           13.333 |       13.333 |
| GMC           |     5 |      234 |                 0.987 |             0.989 |            0.991 |        0.989 |      5     |  5     |            5     |        5     |
| Geo           |     1 |       44 |               nan     |           nan     |          nan     |      nan     |      2.667 |  2.667 |            2.667 |        2.667 |
| HUMMER        |     2 |       81 |                 0.963 |             0.704 |            0.733 |        0.704 |      2     |  2     |            2     |        2     |
| Honda         |     3 |      160 |                 0.525 |             0.604 |            0.506 |        0.456 |      8.667 |  8     |            8.667 |        8.667 |
| Hyundai       |    11 |      430 |                 0.802 |             0.898 |            0.76  |        0.87  |     18.667 | 12.333 |           18.667 |       18.667 |
| Infiniti      |     2 |       66 |                 1     |             0.985 |            0.833 |        0.828 |      3     |  3     |            3     |        3     |
| Isuzu         |     1 |       40 |               nan     |           nan     |          nan     |      nan     |      2     |  2     |            2     |        2     |
| Jaguar        |     1 |       46 |               nan     |           nan     |          nan     |      nan     |      2     |  2     |            2     |        2     |
| Jeep          |     5 |      218 |                 0.803 |             0.774 |            0.771 |        0.771 |      4     |  4     |            4     |        4     |
| Lamborghini   |     4 |      158 |                 0.525 |             0.555 |            0.519 |        0.536 |      3     |  3     |            3     |        3     |
| Land Rover    |     2 |       84 |                 1     |             0.988 |            0.988 |        0.988 |      2     |  2     |            2     |        2     |
| Lincoln       |     1 |       39 |               nan     |           nan     |          nan     |      nan     |      2     |  2     |            2     |        2     |
| MINI          |     1 |       36 |               nan     |           nan     |          nan     |      nan     |      6     |  5.667 |            6     |        6     |
| Maybach       |     1 |       29 |               nan     |           nan     |          nan     |      nan     |      6.667 |  6.333 |            6.667 |        6.667 |
| Mazda         |     1 |       36 |               nan     |           nan     |          nan     |      nan     |      3     |  3     |            3     |        3     |
| McLaren       |     1 |       44 |               nan     |           nan     |          nan     |      nan     |      2     |  2     |            2     |        2     |
| Mercedes-Benz |     6 |      256 |                 0.797 |             0.642 |            0.52  |        0.52  |      3     |  3     |            3     |        3     |
| Mitsubishi    |     1 |       47 |               nan     |           nan     |          nan     |      nan     |      2     |  2     |            2     |        2     |
| Nissan        |     4 |      170 |                 1     |             1     |            1     |        1     |      4     |  4     |            4     |        4     |
| Plymouth      |     1 |       44 |               nan     |           nan     |          nan     |      nan     |      5.667 |  5.667 |            5.667 |        5.667 |
| Porsche       |     1 |       43 |               nan     |           nan     |          nan     |      nan     |      2     |  2     |            2     |        2     |
| Ram           |     1 |       40 |               nan     |           nan     |          nan     |      nan     |      2     |  2     |            2     |        2     |
| Rolls-Royce   |     3 |      110 |                 0.764 |             0.709 |            0.667 |        0.67  |      2.667 |  2.667 |            2.667 |        2.667 |
| Scion         |     1 |       41 |               nan     |           nan     |          nan     |      nan     |      2     |  2     |            2     |        2     |
| Spyker        |     2 |       84 |                 0.631 |             0.869 |            0.81  |        0.806 |      2.667 |  2.667 |            2.667 |        2.667 |
| Suzuki        |     4 |      166 |                 0.657 |             0.809 |            0.735 |        0.747 |      3     |  3     |            3     |        3     |
| Tesla         |     1 |       38 |               nan     |           nan     |          nan     |      nan     |      2     |  2     |            2     |        2     |
| Toyota        |     4 |      161 |                 0.994 |             0.845 |            0.739 |        0.739 |      3     |  3     |            3     |        3     |
| Volkswagen    |     2 |      131 |                 0.672 |             0.664 |            0.672 |        0.672 |      3     |  3     |            3     |        3     |
| Volvo         |     3 |      129 |                 1     |             0.964 |            0.84  |        0.845 |      4.333 |  4.333 |            4.333 |        4.333 |
| smart         |     1 |       40 |               nan     |           nan     |          nan     |      nan     |      5     |  4.667 |            5     |        5     |
