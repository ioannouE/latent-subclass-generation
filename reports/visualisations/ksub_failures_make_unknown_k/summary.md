# ksub failures on test: make

Written at git `ba1a68ae3c6a2b5f3864cbbee3a9ff46207d4421-dirty` from `configs/ksub_failures_make_unknown_k.yaml`; seeds [0, 1, 2]. **154 conflicting images ({'train': 59, 'val': 8, 'test': 87})
are excluded from every split.** Runs (cluster file stem / feature stem): `DINOv3-L k-means K-hat (a2f)` = ksub_frozen_make_large_a2f / dinov3_large; `DINOv3-L k-means K-hat (a1)` = ksub_frozen_make_large_oversplit / dinov3_large; `ksub a2f` = ksub_a2f_make_large_a2f / ksub_a2f_make_large_a2f_s{seed}; `ksub a1` = ksub_a1_make_large_oversplit / ksub_a1_make_large_oversplit_s{seed}. Unknown K (K_c never read): a1 (configs/ksub_make_oversplit.yaml: silhouette K-hat, readout k_max 25) and a2f (configs/ksub_make_a2f.yaml: sil_pca50, k_max 60, frozen K-hat readout). The two use different K estimators, so each has its own frozen DINOv3-L reference (k-means with that K-hat); changes and categories are against a2f's (the first). Nothing is chosen here.

Matched share = share of a subclass's test images in its Hungarian-matched own cluster; failed = < 0.5. Category against
`DINOv3-L k-means K-hat (a2f)`: run only = the run fails and the reference does not; shared = both fail; fixed = only the reference fails.
Partner = the other subclass with most images in the subclass's largest own cluster (seed 0). kNN coarse = kNN@20 on train.

## ACC own per coarse class (mean over seeds)

| coarse_name   |   DINOv3-L k-means K-hat (a2f) |   DINOv3-L k-means K-hat (a1) |   ksub a2f |   ksub a1 |
|:--------------|-------------------------------:|------------------------------:|-----------:|----------:|
| Acura         |                          0.366 |                         0.366 |      0.363 |     0.366 |
| Aston Martin  |                          0.301 |                         0.301 |      0.397 |     0.305 |
| Audi          |                          0.221 |                         0.221 |      0.214 |     0.221 |
| BMW           |                          0.59  |                         0.608 |      0.646 |     0.645 |
| Bentley       |                          0.517 |                         0.517 |      0.522 |     0.513 |
| Bugatti       |                          0.686 |                         0.686 |      0.624 |     0.686 |
| Buick         |                          0.79  |                         0.79  |      0.792 |     0.797 |
| Cadillac      |                          1     |                         1     |      1     |     1     |
| Chevrolet     |                          0.644 |                         0.654 |      0.659 |     0.631 |
| Chrysler      |                          0.992 |                         0.992 |      0.996 |     0.996 |
| Dodge         |                          0.761 |                         0.761 |      0.819 |     0.782 |
| FIAT          |                          0.667 |                         0.667 |      0.856 |     0.678 |
| Ferrari       |                          0.593 |                         0.593 |      0.551 |     0.597 |
| Ford          |                          0.949 |                         0.949 |      0.869 |     0.903 |
| GMC           |                          0.991 |                         0.991 |      0.991 |     0.989 |
| HUMMER        |                          0.733 |                         0.733 |      0.827 |     0.704 |
| Honda         |                          0.506 |                         0.506 |      0.519 |     0.456 |
| Hyundai       |                          0.76  |                         0.76  |      0.704 |     0.87  |
| Infiniti      |                          0.833 |                         0.833 |      0.697 |     0.828 |
| Jeep          |                          0.771 |                         0.771 |      0.622 |     0.771 |
| Lamborghini   |                          0.519 |                         0.519 |      0.622 |     0.536 |
| Land Rover    |                          0.988 |                         0.988 |      0.956 |     0.988 |
| Mercedes-Benz |                          0.52  |                         0.52  |      0.484 |     0.52  |
| Nissan        |                          1     |                         1     |      1     |     1     |
| Rolls-Royce   |                          0.667 |                         0.667 |      0.697 |     0.67  |
| Spyker        |                          0.81  |                         0.81  |      0.714 |     0.806 |
| Suzuki        |                          0.735 |                         0.735 |      0.739 |     0.747 |
| Toyota        |                          0.739 |                         0.739 |      0.737 |     0.739 |
| Volkswagen    |                          0.672 |                         0.672 |      0.712 |     0.672 |
| Volvo         |                          0.84  |                         0.84  |      0.814 |     0.845 |

## Own clusters K per coarse class (mean over seeds; all splits)

| coarse_name   |   K_c |   DINOv3-L k-means K-hat (a2f) |   DINOv3-L k-means K-hat (a1) |   ksub a2f |   ksub a1 |
|:--------------|------:|-------------------------------:|------------------------------:|-----------:|----------:|
| AM General    |     1 |                            2   |                           2   |        2   |       2   |
| Acura         |     6 |                            2   |                           2   |        2   |       2   |
| Aston Martin  |     4 |                            2   |                           2   |        2   |       2   |
| Audi          |    13 |                            2   |                           2   |        2   |       2   |
| BMW           |    13 |                           23   |                          20   |       23   |      13.3 |
| Bentley       |     5 |                            3   |                           3   |        3   |       3   |
| Bugatti       |     2 |                            2   |                           2   |        2   |       2   |
| Buick         |     4 |                            5   |                           5   |        5   |       5   |
| Cadillac      |     3 |                            3   |                           3   |        3   |       3   |
| Chevrolet     |    22 |                           22.7 |                          20.3 |       22.7 |      16   |
| Chrysler      |     6 |                            6   |                           6   |        6   |       6   |
| Daewoo        |     1 |                            3   |                           3   |        3   |       3   |
| Dodge         |    13 |                           12.3 |                          12.3 |       12.3 |      11.7 |
| Eagle         |     1 |                            2.3 |                           2.3 |        2.3 |       2.3 |
| FIAT          |     2 |                            2   |                           2   |        2   |       2   |
| Ferrari       |     4 |                            4.7 |                           4.7 |        4.7 |       4.7 |
| Fisker        |     1 |                            2   |                           2   |        2   |       2   |
| Ford          |    11 |                           13.3 |                          13.3 |       13.3 |      12.3 |
| GMC           |     5 |                            5   |                           5   |        5   |       5   |
| Geo           |     1 |                            2.7 |                           2.7 |        2.7 |       2.7 |
| HUMMER        |     2 |                            2   |                           2   |        2   |       2   |
| Honda         |     3 |                            8.7 |                           8.7 |        8.7 |       8   |
| Hyundai       |    11 |                           18.7 |                          18.7 |       18.7 |      12.3 |
| Infiniti      |     2 |                            3   |                           3   |        3   |       3   |
| Isuzu         |     1 |                            2   |                           2   |        2   |       2   |
| Jaguar        |     1 |                            2   |                           2   |        2   |       2   |
| Jeep          |     5 |                            4   |                           4   |        4   |       4   |
| Lamborghini   |     4 |                            3   |                           3   |        3   |       3   |
| Land Rover    |     2 |                            2   |                           2   |        2   |       2   |
| Lincoln       |     1 |                            2   |                           2   |        2   |       2   |
| MINI          |     1 |                            6   |                           6   |        6   |       5.7 |
| Maybach       |     1 |                            6.7 |                           6.7 |        6.7 |       6.3 |
| Mazda         |     1 |                            3   |                           3   |        3   |       3   |
| McLaren       |     1 |                            2   |                           2   |        2   |       2   |
| Mercedes-Benz |     6 |                            3   |                           3   |        3   |       3   |
| Mitsubishi    |     1 |                            2   |                           2   |        2   |       2   |
| Nissan        |     4 |                            4   |                           4   |        4   |       4   |
| Plymouth      |     1 |                            5.7 |                           5.7 |        5.7 |       5.7 |
| Porsche       |     1 |                            2   |                           2   |        2   |       2   |
| Ram           |     1 |                            2   |                           2   |        2   |       2   |
| Rolls-Royce   |     3 |                            2.7 |                           2.7 |        2.7 |       2.7 |
| Scion         |     1 |                            2   |                           2   |        2   |       2   |
| Spyker        |     2 |                            2.7 |                           2.7 |        2.7 |       2.7 |
| Suzuki        |     4 |                            3   |                           3   |        3   |       3   |
| Tesla         |     1 |                            2   |                           2   |        2   |       2   |
| Toyota        |     4 |                            3   |                           3   |        3   |       3   |
| Volkswagen    |     2 |                            3   |                           3   |        3   |       3   |
| Volvo         |     3 |                            4.3 |                           4.3 |        4.3 |       4.3 |
| smart         |     1 |                            5   |                           5   |        5   |       4.7 |

## Subclasses per category

| run                          |   fixed |   ok |   run only |   shared |
|:-----------------------------|--------:|-----:|-----------:|---------:|
| DINOv3-L k-means K-hat (a2f) |       0 |  123 |          0 |       47 |
| DINOv3-L k-means K-hat (a1)  |       0 |  122 |          1 |       47 |
| ksub a2f                     |      13 |  114 |          9 |       34 |
| ksub a1                      |       4 |  119 |          4 |       43 |

## ksub a2f: largest losses against DINOv3-L k-means K-hat (a2f)

| coarse_name   | fine_name                                      |   n |   ref |   matched | seeds          | partner_name                          |
|:--------------|:-----------------------------------------------|----:|------:|----------:|:---------------|:--------------------------------------|
| Audi          | Audi V8 Sedan                                  |  38 | 1     |     0     | 0.00 0.00 0.00 | Audi S4 Sedan                         |
| Mercedes-Benz | Mercedes-Benz Sprinter Van                     |  40 | 1     |     0     | 0.00 0.00 0.00 | Mercedes-Benz C-Class Sedan           |
| Acura         | Acura TL Type-S                                |  42 | 1     |     0.333 | 1.00 0.00 0.00 | Acura TL Sedan                        |
| Chevrolet     | Chevrolet Silverado 1500 Hybrid Crew Cab       |  39 | 0.795 |     0.325 | 0.54 0.44 0.00 | Chevrolet Silverado 1500 Extended Cab |
| Ferrari       | Ferrari 458 Italia Coupe                       |  40 | 0.775 |     0.35  | 0.00 0.60 0.45 | Ferrari California Convertible        |
| Ford          | Ford F-150 Regular Cab                         |  87 | 0.893 |     0.483 | 0.43 0.48 0.54 | nan                                   |
| Rolls-Royce   | Rolls-Royce Phantom Drophead Coupe Convertible |  30 | 0.578 |     0.267 | 0.73 0.07 0.00 | Rolls-Royce Ghost Sedan               |
| Chevrolet     | Chevrolet Corvette Ron Fellows Edition Z06     |  37 | 0.658 |     0.378 | 0.62 0.00 0.51 | Chevrolet Corvette ZR1                |
| Chevrolet     | Chevrolet Express Van                          |  33 | 0.545 |     0.303 | 0.30 0.30 0.30 | Chevrolet Express Cargo Van           |

## ksub a2f: hardest shared failures

| coarse_name   | fine_name                                         |   n |   ref |   matched | seeds          | partner_name                        |
|:--------------|:--------------------------------------------------|----:|------:|----------:|:---------------|:------------------------------------|
| Acura         | Acura RL Sedan                                    |  29 | 0     |         0 | 0.00 0.00 0.00 | Acura TL Type-S                     |
| Acura         | Acura TSX Sedan                                   |  40 | 0     |         0 | 0.00 0.00 0.00 | Acura TL Type-S                     |
| Acura         | Acura ZDX Hatchback                               |  39 | 0     |         0 | 0.00 0.00 0.00 | Acura TL Type-S                     |
| Aston Martin  | Aston Martin Virage Convertible                   |  33 | 0     |         0 | 0.00 0.00 0.00 | Aston Martin V8 Vantage Convertible |
| Audi          | Audi RS 4 Convertible                             |  36 | 0     |         0 | 0.00 0.00 0.00 | Audi S4 Sedan                       |
| Audi          | Audi A5 Coupe                                     |  35 | 0     |         0 | 0.00 0.00 0.00 | Audi S4 Sedan                       |
| Audi          | Audi 100 Sedan                                    |  37 | 0     |         0 | 0.00 0.00 0.00 | Audi S4 Sedan                       |
| Audi          | Audi 100 Wagon                                    |  41 | 0     |         0 | 0.00 0.00 0.00 | Audi S4 Sedan                       |
| Audi          | Audi TT Hatchback                                 |  36 | 0     |         0 | 0.00 0.00 0.00 | Audi R8 Coupe                       |
| Audi          | Audi S6 Sedan                                     |  46 | 0     |         0 | 0.00 0.00 0.00 | Audi S4 Sedan                       |
| Audi          | Audi S5 Convertible                               |  41 | 0     |         0 | 0.00 0.00 0.00 | Audi S4 Sedan                       |
| Audi          | Audi S5 Coupe                                     |  40 | 0     |         0 | 0.00 0.00 0.00 | Audi S4 Sedan                       |
| Audi          | Audi TT RS Coupe                                  |  35 | 0     |         0 | 0.00 0.00 0.00 | Audi R8 Coupe                       |
| Bentley       | Bentley Continental Supersports Conv. Convertible |  36 | 0.472 |         0 | 0.00 0.00 0.00 | Bentley Continental GT Coupe        |
| Mercedes-Benz | Mercedes-Benz E-Class Sedan                       |  43 | 0     |         0 | 0.00 0.00 0.00 | Mercedes-Benz C-Class Sedan         |

## ksub a2f: most frequent coarse confusions (kNN@20, share of the true class)

| true_name   | pred_name     |   rate |   rate_ref |
|:------------|:--------------|-------:|-----------:|
| Ram         | Chrysler      | 0.2333 |     0.125  |
| GMC         | Chevrolet     | 0.2165 |     0.1496 |
| Maybach     | Mercedes-Benz | 0.1494 |     0.1379 |
| Ram         | Dodge         | 0.1333 |     0.075  |
