# ksub failures on test: make

Written at git `ba1a68ae3c6a2b5f3864cbbee3a9ff46207d4421-dirty` from `configs/ksub_failures_make.yaml`; seeds [0, 1, 2]. **154 conflicting images ({'train': 59, 'val': 8, 'test': 87})
are excluded from every split.** Runs (cluster file stem / feature stem): `DINOv3-L k-means` = ksub_frozen_large_final / dinov3_large; `ksub final` = ksub_tau0025_large_final / ksub_tau0025_large_final_s{seed}. ksub run: ksub final (the maskcon_new val choice carried over unchanged), the only ksub run on this split that does not collapse the subclasses. Reference: frozen DINOv3-L clustered with K_c by k-means (diffusion maps were not run on this split).

Matched share = share of a subclass's test images in its Hungarian-matched own cluster; failed = < 0.5. Category against
`DINOv3-L k-means`: run only = the run fails and the reference does not; shared = both fail; fixed = only the reference fails.
Partner = the other subclass with most images in the subclass's largest own cluster (seed 0). kNN coarse = kNN@20 on train.

## ACC own per coarse class (mean over seeds)

| coarse_name   |   DINOv3-L k-means |   ksub final |
|:--------------|-------------------:|-------------:|
| Acura         |              0.901 |        0.957 |
| Aston Martin  |              0.44  |        0.444 |
| Audi          |              0.498 |        0.55  |
| BMW           |              0.59  |        0.635 |
| Bentley       |              0.743 |        0.741 |
| Bugatti       |              0.686 |        0.686 |
| Buick         |              0.818 |        0.857 |
| Cadillac      |              1     |        1     |
| Chevrolet     |              0.658 |        0.673 |
| Chrysler      |              0.992 |        0.996 |
| Dodge         |              0.755 |        0.796 |
| FIAT          |              0.667 |        0.672 |
| Ferrari       |              0.656 |        0.669 |
| Ford          |              0.998 |        0.992 |
| GMC           |              0.991 |        0.99  |
| HUMMER        |              0.733 |        0.708 |
| Honda         |              0.512 |        0.512 |
| Hyundai       |              0.804 |        0.888 |
| Infiniti      |              1     |        1     |
| Jeep          |              0.803 |        0.798 |
| Lamborghini   |              0.568 |        0.648 |
| Land Rover    |              0.988 |        0.988 |
| Mercedes-Benz |              0.797 |        0.803 |
| Nissan        |              1     |        1     |
| Rolls-Royce   |              0.761 |        0.758 |
| Spyker        |              0.833 |        0.837 |
| Suzuki        |              0.753 |        0.767 |
| Toyota        |              1     |        1     |
| Volkswagen    |              0.672 |        0.672 |
| Volvo         |              1     |        1     |

## Own clusters K per coarse class (mean over seeds; all splits)

| coarse_name   |   K_c |   DINOv3-L k-means |   ksub final |
|:--------------|------:|-------------------:|-------------:|
| AM General    |     1 |                  1 |            1 |
| Acura         |     6 |                  6 |            6 |
| Aston Martin  |     4 |                  4 |            4 |
| Audi          |    13 |                 13 |           13 |
| BMW           |    13 |                 13 |           13 |
| Bentley       |     5 |                  5 |            5 |
| Bugatti       |     2 |                  2 |            2 |
| Buick         |     4 |                  4 |            4 |
| Cadillac      |     3 |                  3 |            3 |
| Chevrolet     |    22 |                 22 |           22 |
| Chrysler      |     6 |                  6 |            6 |
| Daewoo        |     1 |                  1 |            1 |
| Dodge         |    13 |                 13 |           13 |
| Eagle         |     1 |                  1 |            1 |
| FIAT          |     2 |                  2 |            2 |
| Ferrari       |     4 |                  4 |            4 |
| Fisker        |     1 |                  1 |            1 |
| Ford          |    11 |                 11 |           11 |
| GMC           |     5 |                  5 |            5 |
| Geo           |     1 |                  1 |            1 |
| HUMMER        |     2 |                  2 |            2 |
| Honda         |     3 |                  3 |            3 |
| Hyundai       |    11 |                 11 |           11 |
| Infiniti      |     2 |                  2 |            2 |
| Isuzu         |     1 |                  1 |            1 |
| Jaguar        |     1 |                  1 |            1 |
| Jeep          |     5 |                  5 |            5 |
| Lamborghini   |     4 |                  4 |            4 |
| Land Rover    |     2 |                  2 |            2 |
| Lincoln       |     1 |                  1 |            1 |
| MINI          |     1 |                  1 |            1 |
| Maybach       |     1 |                  1 |            1 |
| Mazda         |     1 |                  1 |            1 |
| McLaren       |     1 |                  1 |            1 |
| Mercedes-Benz |     6 |                  6 |            6 |
| Mitsubishi    |     1 |                  1 |            1 |
| Nissan        |     4 |                  4 |            4 |
| Plymouth      |     1 |                  1 |            1 |
| Porsche       |     1 |                  1 |            1 |
| Ram           |     1 |                  1 |            1 |
| Rolls-Royce   |     3 |                  3 |            3 |
| Scion         |     1 |                  1 |            1 |
| Spyker        |     2 |                  2 |            2 |
| Suzuki        |     4 |                  4 |            4 |
| Tesla         |     1 |                  1 |            1 |
| Toyota        |     4 |                  4 |            4 |
| Volkswagen    |     2 |                  2 |            2 |
| Volvo         |     3 |                  3 |            3 |
| smart         |     1 |                  1 |            1 |

## Subclasses per category

| run              |   fixed |   ok |   run only |   shared |
|:-----------------|--------:|-----:|-----------:|---------:|
| DINOv3-L k-means |       0 |  135 |          0 |       35 |
| ksub final       |       5 |  133 |          2 |       30 |

## ksub final: largest losses against DINOv3-L k-means

| coarse_name   | fine_name                             |   n |   ref |   matched | seeds          | partner_name                           |
|:--------------|:--------------------------------------|----:|------:|----------:|:---------------|:---------------------------------------|
| Chevrolet     | Chevrolet Express Cargo Van           |  26 | 0.564 |     0     | 0.00 0.00 0.00 | Chevrolet Express Van                  |
| Chevrolet     | Chevrolet Silverado 1500 Extended Cab |  43 | 0.69  |     0.271 | 0.00 0.42 0.40 | Chevrolet Silverado 2500HD Regular Cab |

## ksub final: hardest shared failures

| coarse_name   | fine_name                                  |   n |   ref |   matched | seeds          | partner_name                          |
|:--------------|:-------------------------------------------|----:|------:|----------:|:---------------|:--------------------------------------|
| Dodge         | Dodge Dakota Club Cab                      |  38 | 0     |     0     | 0.00 0.00 0.00 | Dodge Dakota Crew Cab                 |
| Honda         | Honda Accord Sedan                         |  38 | 0     |     0     | 0.00 0.00 0.00 | Honda Accord Coupe                    |
| Aston Martin  | Aston Martin Virage Coupe                  |  37 | 0.189 |     0.135 | 0.14 0.14 0.14 | Aston Martin Virage Convertible       |
| Chevrolet     | Chevrolet Silverado 1500 Hybrid Crew Cab   |  39 | 0.487 |     0.162 | 0.49 0.00 0.00 | Chevrolet Silverado 1500 Extended Cab |
| Mercedes-Benz | Mercedes-Benz E-Class Sedan                |  43 | 0.163 |     0.171 | 0.16 0.16 0.19 | Mercedes-Benz C-Class Sedan           |
| BMW           | BMW 3 Series Wagon                         |  41 | 0.35  |     0.195 | 0.15 0.24 0.20 | BMW M3 Coupe                          |
| Aston Martin  | Aston Martin V8 Vantage Convertible        |  45 | 0.193 |     0.2   | 0.20 0.20 0.20 | Aston Martin V8 Vantage Coupe         |
| Audi          | Audi S5 Coupe                              |  40 | 0.4   |     0.225 | 0.23 0.23 0.23 | Audi A5 Coupe                         |
| BMW           | BMW 1 Series Convertible                   |  35 | 0.305 |     0.229 | 0.34 0.00 0.34 | BMW 1 Series Coupe                    |
| Audi          | Audi S5 Convertible                        |  41 | 0.089 |     0.244 | 0.07 0.61 0.05 | Audi A5 Coupe                         |
| Audi          | Audi TT Hatchback                          |  36 | 0     |     0.296 | 0.61 0.00 0.28 | Audi TTS Coupe                        |
| Chevrolet     | Chevrolet Avalanche Crew Cab               |  45 | 0.2   |     0.304 | 0.69 0.00 0.22 | Chevrolet Tahoe Hybrid SUV            |
| BMW           | BMW ActiveHybrid 5 Sedan                   |  34 | 0     |     0.304 | 0.29 0.35 0.26 | BMW 3 Series Sedan                    |
| Lamborghini   | Lamborghini Gallardo LP 570-4 Superleggera |  35 | 0.314 |     0.314 | 0.31 0.31 0.31 | Lamborghini Aventador Coupe           |
| Audi          | Audi S4 Sedan                              |  84 | 0.246 |     0.321 | 0.32 0.32 0.32 | Audi RS 4 Convertible                 |

## ksub final: most frequent coarse confusions (kNN@20, share of the true class)

| true_name     | pred_name   |   rate |   rate_ref |
|:--------------|:------------|-------:|-----------:|
| GMC           | Chevrolet   | 0.265  |     0.1496 |
| Ram           | Dodge       | 0.1    |     0.075  |
| Ram           | Chrysler    | 0.0667 |     0.125  |
| Mercedes-Benz | Dodge       | 0.0443 |     0.0391 |
