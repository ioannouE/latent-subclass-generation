# ksub failures on test: maskcon_new

Written at git `ba1a68ae3c6a2b5f3864cbbee3a9ff46207d4421-dirty` from `configs/ksub_failures_maskcon_new_unknown_k.yaml`; seeds [0, 1, 2]. **211 conflicting images ({'train': 98, 'val': 12, 'test': 101})
are excluded from every split.** Runs (cluster file stem / feature stem): `DINOv3-L k-means K-hat` = ksub_frozen_bodytype_new_large_kest / dinov3_large; `ksub a1` = ksub_a1_bodytype_new_large_kest / ksub_a1_bodytype_new_large_kest_s{seed}; `ksub a2f` = ksub_a2f_bodytype_new_large_merge / ksub_a2f_bodytype_new_large_merge_s{seed}. Unknown K (K_c never read): a1 (the val choice, plug-in K-hat for training, re-estimated readout; configs/ksub_maskcon_new_kest_test.yaml) and a2f (2 x K-hat training, frozen K-hat readout; configs/ksub_maskcon_new_a2f_test.yaml). K estimator sil_pca50, k_max 60. Reference: frozen DINOv3-L, k-means with the same K-hat on train features, nearest centroid (identical in both configs). Nothing is chosen here.

Matched share = share of a subclass's test images in its Hungarian-matched own cluster; failed = < 0.5. Category against
`DINOv3-L k-means K-hat`: run only = the run fails and the reference does not; shared = both fail; fixed = only the reference fails.
Partner = the other subclass with most images in the subclass's largest own cluster (seed 0). kNN coarse = kNN@20 on train.

## ACC own per coarse class (mean over seeds)

| coarse_name   |   DINOv3-L k-means K-hat |   ksub a1 |   ksub a2f |
|:--------------|-------------------------:|----------:|-----------:|
| Cab           |                    0.358 |     0.358 |      0.345 |
| Convertible   |                    0.778 |     0.777 |      0.788 |
| Coupe         |                    0.736 |     0.765 |      0.762 |
| Hatchback     |                    0.799 |     0.821 |      0.768 |
| SUV           |                    0.842 |     0.826 |      0.883 |
| Sedan         |                    0.723 |     0.613 |      0.762 |
| Van           |                    0.686 |     0.718 |      0.665 |
| Wagon         |                    0.83  |     0.84  |      0.732 |

## Own clusters K per coarse class (mean over seeds; all splits)

| coarse_name   |   K_c |   DINOv3-L k-means K-hat |   ksub a1 |   ksub a2f |
|:--------------|------:|-------------------------:|----------:|-----------:|
| Cab           |    18 |                      6.7 |       6.7 |        6.7 |
| Convertible   |    30 |                     34   |      28   |       34   |
| Coupe         |    29 |                     38.3 |      28.3 |       38.3 |
| Hatchback     |    14 |                     22   |      19.7 |       22   |
| SUV           |    36 |                     36.3 |      33.3 |       36.3 |
| Sedan         |    50 |                     47.3 |      33.3 |       47.3 |
| Van           |    13 |                     11   |      11   |       11   |
| Wagon         |     6 |                      5   |       5   |        5   |

## Subclasses per category

| run                    |   fixed |   ok |   run only |   shared |
|:-----------------------|--------:|-----:|-----------:|---------:|
| DINOv3-L k-means K-hat |       0 |  154 |          0 |       42 |
| ksub a1                |       8 |  136 |         18 |       34 |
| ksub a2f               |      16 |  146 |          8 |       26 |

## ksub a1: largest losses against DINOv3-L k-means K-hat

| coarse_name   | fine_name                          |   n |   ref |   matched | seeds          | partner_name                      |
|:--------------|:-----------------------------------|----:|------:|----------:|:---------------|:----------------------------------|
| Coupe         | Bentley Continental GT Coupe 2012  |  30 | 0.656 |     0     | 0.00 0.00 0.00 | Bentley Continental GT Coupe 2007 |
| SUV           | Infiniti QX56 SUV 2011             |  32 | 0.969 |     0.323 | 0.00 0.00 0.97 | Toyota Sequoia SUV 2012           |
| Sedan         | Tesla Model S Sedan 2012           |  38 | 0.921 |     0.333 | 0.00 0.00 1.00 | Fisker Karma Sedan 2012           |
| Sedan         | Acura TSX Sedan 2012               |  40 | 0.875 |     0.292 | 0.00 0.00 0.88 | Acura TL Sedan 2012               |
| Sedan         | Hyundai Sonata Hybrid Sedan 2012   |  33 | 0.859 |     0.283 | 0.00 0.00 0.85 | Chevrolet Sonic Sedan 2012        |
| Sedan         | Buick Verano Sedan 2012            |  36 | 0.861 |     0.287 | 0.86 0.00 0.00 | Buick Regal GS 2012               |
| Sedan         | Honda Accord Sedan 2012            |  38 | 0.868 |     0.325 | 0.00 0.00 0.97 | Hyundai Genesis Sedan 2012        |
| SUV           | BMW X5 SUV 2007                    |  41 | 0.756 |     0.244 | 0.73 0.00 0.00 | BMW X6 SUV 2012                   |
| Sedan         | Chevrolet Malibu Hybrid Sedan 2010 |  38 | 0.596 |     0.096 | 0.29 0.00 0.00 | Cadillac CTS-V Sedan 2012         |
| Sedan         | Suzuki SX4 Sedan 2012              |  40 | 0.908 |     0.425 | 0.65 0.00 0.62 | Suzuki Aerio Sedan 2007           |
| Sedan         | Buick Regal GS 2012                |  35 | 0.762 |     0.333 | 0.00 0.00 1.00 | Buick Verano Sedan 2012           |
| Sedan         | Chevrolet Impala Sedan 2007        |  43 | 0.853 |     0.496 | 0.67 0.00 0.81 | Chevrolet Malibu Sedan 2007       |
| Convertible   | Maybach Landaulet Convertible 2012 |  29 | 0.667 |     0.333 | 1.00 0.00 0.00 | nan                               |
| Sedan         | Audi S6 Sedan 2011                 |  46 | 0.659 |     0.333 | 0.00 1.00 0.00 | Audi S4 Sedan 2007                |
| Coupe         | Audi A5 Coupe 2012                 |  35 | 0.648 |     0.324 | 0.00 0.00 0.97 | Audi S5 Coupe 2012                |

## ksub a1: hardest shared failures

| coarse_name   | fine_name                                   |   n |   ref |   matched | seeds          | partner_name                               |
|:--------------|:--------------------------------------------|----:|------:|----------:|:---------------|:-------------------------------------------|
| Cab           | Chevrolet Silverado 2500HD Regular Cab 2012 |  38 | 0.158 |     0     | 0.00 0.00 0.00 | Chevrolet Avalanche Crew Cab 2012          |
| Cab           | Chevrolet Silverado 1500 Regular Cab 2012   |  41 | 0     |     0     | 0.00 0.00 0.00 | Chevrolet Avalanche Crew Cab 2012          |
| Cab           | Dodge Dakota Club Cab 2007                  |  38 | 0     |     0     | 0.00 0.00 0.00 | Dodge Ram Pickup 3500 Quad Cab 2009        |
| Cab           | Ford F-150 Regular Cab 2012                 |  42 | 0     |     0     | 0.00 0.00 0.00 | Ford F-150 Regular Cab 2007                |
| Cab           | GMC Canyon Extended Cab 2012                |  39 | 0.274 |     0     | 0.00 0.00 0.00 | Chevrolet Avalanche Crew Cab 2012          |
| Cab           | HUMMER H3T Crew Cab 2010                    |  39 | 0     |     0     | 0.00 0.00 0.00 | HUMMER H2 SUT Crew Cab 2009                |
| Sedan         | Acura RL Sedan 2012                         |  29 | 0.276 |     0     | 0.00 0.00 0.00 | Acura TL Sedan 2012                        |
| Sedan         | Audi 100 Sedan 1994                         |  37 | 0     |     0     | 0.00 0.00 0.00 | Audi V8 Sedan 1994                         |
| Sedan         | BMW ActiveHybrid 5 Sedan 2012               |  34 | 0.373 |     0     | 0.00 0.00 0.00 | BMW 3 Series Sedan 2012                    |
| Sedan         | Hyundai Accent Sedan 2012                   |  24 | 0     |     0     | 0.00 0.00 0.00 | Chevrolet Sonic Sedan 2012                 |
| Sedan         | Hyundai Azera Sedan 2012                    |  42 | 0.317 |     0     | 0.00 0.00 0.00 | Hyundai Sonata Sedan 2012                  |
| Sedan         | Rolls-Royce Ghost Sedan 2012                |  37 | 0.342 |     0     | 0.00 0.00 0.00 | Rolls-Royce Phantom Sedan 2012             |
| Wagon         | Dodge Caliber Wagon 2012                    |  35 | 0     |     0     | 0.00 0.00 0.00 | Dodge Caliber Wagon 2007                   |
| Van           | Chevrolet Express Cargo Van 2007            |  26 | 0     |     0     | 0.00 0.00 0.00 | GMC Savana Van 2012                        |
| Sedan         | Bentley Mulsanne Sedan 2011                 |  35 | 0     |     0.019 | 0.06 0.00 0.00 | Bentley Continental Flying Spur Sedan 2007 |

## ksub a1: most frequent coarse confusions (kNN@20, share of the true class)

| true_name   | pred_name   |   rate |   rate_ref |
|:------------|:------------|-------:|-----------:|
| Wagon       | Sedan       | 0.0512 |     0.1701 |
| Hatchback   | Coupe       | 0.0432 |     0.042  |
| Coupe       | Convertible | 0.0263 |     0.0531 |
