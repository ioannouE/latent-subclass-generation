# Metric validation (controls x metrics)

Provenance: git `1e369aa5855d6e0603208710450ca2f503e4ad47-dirty`, seed 0, config `/nvme/h/eioannou/code/latent-subclass-generation/configs/metric_validation.yaml`, eval config `configs/eval_generation_breeds_entity30.yaml`, label scheme `breeds_entity30`. conflicting images (same photo under different fine labels) are left out of every split: {'train': 1064, 'val': 125, 'test': 123} (train / val / test).

Floor = c2_oracle_split (A), c2_oracle_real (B, set single_test_k5). Verdicts: ok = expected and clearly worse than the floor; MISSED = expected, not worse; also = worse though not expected; same = unchanged.

## Expected failures that were missed: 0

none

## Ceiling: what real images score

E1 and B1 are bounded by the fine evaluator's accuracy on real test images, 0.881 (the B1 row uses train images, which the evaluator has seen). G7 is the rate of unseen real images, a reference and not a bound.

| use_case   | metric                         | better   |   value | control         |
|:-----------|:-------------------------------|:---------|--------:|:----------------|
| A          | G1 FID                         | lower    |  7.0309 | c0_real_train   |
| A          | G1 KID                         | lower    |  0.0003 | c0_real_train   |
| A          | G1 recall                      | higher   |  0.7707 | c0_real_train   |
| A          | G2 make acc                    | higher   |  0.9439 | c2_oracle_split |
| A          | G2 prevalence TV               | lower    |  0.0085 | c2_oracle_split |
| A          | G3 TV                          | lower    |  0.0313 | c2_oracle_split |
| A          | G3 KL                          | lower    |  0.0036 | c2_oracle_split |
| A          | G4 covered                     | higher   |  1      | c2_oracle_split |
| A          | G4 rare covered                | higher   |  1      | c2_oracle_split |
| A          | G5 excess KID                  | lower    | -0.1112 | c2_oracle_split |
| A          | G5 KID ratio (ill-conditioned) | lower    | -0.0229 | c2_oracle_split |
| A          | G5 coverage ratio              | higher   |  1.0978 | c2_oracle_split |
| A          | G7 copies                      | lower    |  0.0342 | c2_oracle_split |
| A          | CAS coarse                     | higher   |  0.9339 | c0_real_train   |
| A          | CAS subclass                   | higher   |  0.868  | c0_real_train   |
| A          | G6 purity                      | higher   |  0.9203 | c2_oracle_split |
| A          | G6 matched KID                 | lower    |  0.0038 | c2_oracle_split |

## All controls

| use_case   | control               | metric                         |    value |       lo |       hi |   floor | expected   | worse_than_floor   | verdict   |
|:-----------|:----------------------|:-------------------------------|---------:|---------:|---------:|--------:|:-----------|:-------------------|:----------|
| A          | c2_oracle_split       | G1 FID                         |  10.4526 | nan      | nan      | 10.4526 | False      | False              | floor     |
| A          | c0_real_train         | G1 FID                         |   7.0309 | nan      | nan      | 10.4526 | False      | False              | same      |
| A          | c1_copy_train         | G1 FID                         |   7.0532 | nan      | nan      | 10.4526 | False      | False              | same      |
| A          | c3_coarse_only        | G1 FID                         |   7.0604 | nan      | nan      | 10.4526 | False      | False              | same      |
| A          | c4_prototype_collapse | G1 FID                         | 104.187  | nan      | nan      | 10.4526 | False      | True               | also      |
| A          | c5_majority_only      | G1 FID                         |  66.4502 | nan      | nan      | 10.4526 | False      | True               | also      |
| A          | c6_degraded           | G1 FID                         |  49.997  | nan      | nan      | 10.4526 | True       | True               | ok        |
| A          | c2_oracle_split       | G1 KID                         |  -0      | nan      | nan      | -0      | False      | False              | floor     |
| A          | c0_real_train         | G1 KID                         |   0.0003 | nan      | nan      | -0      | False      | True               | also      |
| A          | c1_copy_train         | G1 KID                         |   0.0003 | nan      | nan      | -0      | False      | True               | also      |
| A          | c3_coarse_only        | G1 KID                         |   0.0003 | nan      | nan      | -0      | False      | True               | also      |
| A          | c4_prototype_collapse | G1 KID                         |   0.0157 | nan      | nan      | -0      | False      | True               | also      |
| A          | c5_majority_only      | G1 KID                         |   0.0043 | nan      | nan      | -0      | False      | True               | also      |
| A          | c6_degraded           | G1 KID                         |   0.0277 | nan      | nan      | -0      | True       | True               | ok        |
| A          | c2_oracle_split       | G1 recall                      |   0.7994 | nan      | nan      |  0.7994 | False      | False              | floor     |
| A          | c0_real_train         | G1 recall                      |   0.7707 | nan      | nan      |  0.7994 | False      | False              | same      |
| A          | c1_copy_train         | G1 recall                      |   0.767  | nan      | nan      |  0.7994 | False      | False              | same      |
| A          | c3_coarse_only        | G1 recall                      |   0.7736 | nan      | nan      |  0.7994 | False      | False              | same      |
| A          | c4_prototype_collapse | G1 recall                      |   0      | nan      | nan      |  0.7994 | True       | True               | ok        |
| A          | c5_majority_only      | G1 recall                      |   0.2538 | nan      | nan      |  0.7994 | False      | True               | also      |
| A          | c6_degraded           | G1 recall                      |   0.6613 | nan      | nan      |  0.7994 | False      | False              | same      |
| A          | c2_oracle_split       | G2 make acc                    |   0.9439 |   0.9382 |   0.9492 |  0.9439 | False      | False              | floor     |
| A          | c0_real_train         | G2 make acc                    |   0.9986 |   0.9979 |   0.9992 |  0.9439 | False      | False              | same      |
| A          | c1_copy_train         | G2 make acc                    |   0.998  |   0.9971 |   0.9987 |  0.9439 | False      | False              | same      |
| A          | c3_coarse_only        | G2 make acc                    |   0.9981 |   0.9973 |   0.9988 |  0.9439 | False      | False              | same      |
| A          | c4_prototype_collapse | G2 make acc                    |   1      |   1      |   1      |  0.9439 | False      | False              | same      |
| A          | c5_majority_only      | G2 make acc                    |   0.9987 |   0.9981 |   0.9993 |  0.9439 | False      | False              | same      |
| A          | c6_degraded           | G2 make acc                    |   0.8355 |   0.8293 |   0.8415 |  0.9439 | False      | True               | also      |
| A          | c2_oracle_split       | G2 prevalence TV               |   0.0085 | nan      | nan      |  0.0085 | False      | False              | floor     |
| A          | c0_real_train         | G2 prevalence TV               |   0.0209 | nan      | nan      |  0.0085 | False      | True               | also      |
| A          | c1_copy_train         | G2 prevalence TV               |   0.0009 | nan      | nan      |  0.0085 | False      | False              | same      |
| A          | c3_coarse_only        | G2 prevalence TV               |   0.0012 | nan      | nan      |  0.0085 | False      | False              | same      |
| A          | c4_prototype_collapse | G2 prevalence TV               |   0      | nan      | nan      |  0.0085 | False      | False              | same      |
| A          | c5_majority_only      | G2 prevalence TV               |   0.0012 | nan      | nan      |  0.0085 | False      | False              | same      |
| A          | c6_degraded           | G2 prevalence TV               |   0.0455 | nan      | nan      |  0.0085 | False      | True               | also      |
| A          | c2_oracle_split       | G3 TV                          |   0.0313 | nan      | nan      |  0.0313 | False      | False              | floor     |
| A          | c0_real_train         | G3 TV                          |   0.0591 | nan      | nan      |  0.0313 | False      | True               | also      |
| A          | c1_copy_train         | G3 TV                          |   0.0564 | nan      | nan      |  0.0313 | False      | True               | also      |
| A          | c3_coarse_only        | G3 TV                          |   0.0513 | nan      | nan      |  0.0313 | True       | True               | ok        |
| A          | c4_prototype_collapse | G3 TV                          |   0.0596 | nan      | nan      |  0.0313 | False      | True               | also      |
| A          | c5_majority_only      | G3 TV                          |   0.8735 | nan      | nan      |  0.0313 | True       | True               | ok        |
| A          | c6_degraded           | G3 TV                          |   0.1236 | nan      | nan      |  0.0313 | False      | True               | also      |
| A          | c2_oracle_split       | G3 KL                          |   0.0036 | nan      | nan      |  0.0036 | False      | False              | floor     |
| A          | c0_real_train         | G3 KL                          |   0.0127 | nan      | nan      |  0.0036 | False      | True               | also      |
| A          | c1_copy_train         | G3 KL                          |   0.01   | nan      | nan      |  0.0036 | False      | True               | also      |
| A          | c3_coarse_only        | G3 KL                          |   0.0081 | nan      | nan      |  0.0036 | True       | True               | ok        |
| A          | c4_prototype_collapse | G3 KL                          |   0.0241 | nan      | nan      |  0.0036 | False      | True               | also      |
| A          | c5_majority_only      | G3 KL                          |   3.1584 | nan      | nan      |  0.0036 | True       | True               | ok        |
| A          | c6_degraded           | G3 KL                          |   0.0636 | nan      | nan      |  0.0036 | False      | True               | also      |
| A          | c2_oracle_split       | G4 covered                     |   1      | nan      | nan      |  1      | False      | False              | floor     |
| A          | c0_real_train         | G4 covered                     |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c1_copy_train         | G4 covered                     |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c3_coarse_only        | G4 covered                     |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c4_prototype_collapse | G4 covered                     |   0.9958 | nan      | nan      |  1      | False      | False              | same      |
| A          | c5_majority_only      | G4 covered                     |   0.125  | nan      | nan      |  1      | True       | True               | ok        |
| A          | c6_degraded           | G4 covered                     |   0.9958 | nan      | nan      |  1      | False      | False              | same      |
| A          | c2_oracle_split       | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | floor     |
| A          | c0_real_train         | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c1_copy_train         | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c3_coarse_only        | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c4_prototype_collapse | G4 rare covered                |   0.9773 | nan      | nan      |  1      | False      | False              | same      |
| A          | c5_majority_only      | G4 rare covered                |   0      | nan      | nan      |  1      | True       | True               | ok        |
| A          | c6_degraded           | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c2_oracle_split       | G5 excess KID                  |  -0.1112 |  -0.1149 |  -0.0852 | -0.1112 | False      | False              | floor     |
| A          | c0_real_train         | G5 excess KID                  |  -0.004  |  -0.0119 |   0.0082 | -0.1112 | False      | True               | also      |
| A          | c1_copy_train         | G5 excess KID                  |   0.0056 |  -0.0069 |   0.0134 | -0.1112 | False      | True               | also      |
| A          | c3_coarse_only        | G5 excess KID                  |   0.0068 |  -0.0009 |   0.02   | -0.1112 | False      | True               | also      |
| A          | c4_prototype_collapse | G5 excess KID                  |   3.1522 |   3.1475 |   3.1635 | -0.1112 | True       | True               | ok        |
| A          | c5_majority_only      | G5 excess KID                  |   0.0031 |  -0.001  |   0.0072 | -0.1112 | False      | True               | also      |
| A          | c6_degraded           | G5 excess KID                  |   2.735  |   2.7201 |   2.7513 | -0.1112 | False      | True               | also      |
| A          | c2_oracle_split       | G5 KID ratio (ill-conditioned) |  -0.0229 | nan      | nan      | -0.0229 | False      | False              | floor     |
| A          | c0_real_train         | G5 KID ratio (ill-conditioned) |   0.9793 | nan      | nan      | -0.0229 | False      | True               | also      |
| A          | c1_copy_train         | G5 KID ratio (ill-conditioned) |   1.3507 | nan      | nan      | -0.0229 | False      | True               | also      |
| A          | c3_coarse_only        | G5 KID ratio (ill-conditioned) |   1.107  | nan      | nan      | -0.0229 | False      | True               | also      |
| A          | c4_prototype_collapse | G5 KID ratio (ill-conditioned) |  38.2674 | nan      | nan      | -0.0229 | False      | True               | also      |
| A          | c5_majority_only      | G5 KID ratio (ill-conditioned) |   1.1691 | nan      | nan      | -0.0229 | False      | True               | also      |
| A          | c6_degraded           | G5 KID ratio (ill-conditioned) |  39.2482 | nan      | nan      | -0.0229 | False      | True               | also      |
| A          | c2_oracle_split       | G5 coverage ratio              |   1.0978 | nan      | nan      |  1.0978 | False      | False              | floor     |
| A          | c0_real_train         | G5 coverage ratio              |   0.9987 | nan      | nan      |  1.0978 | False      | False              | same      |
| A          | c1_copy_train         | G5 coverage ratio              |   0.996  | nan      | nan      |  1.0978 | False      | False              | same      |
| A          | c3_coarse_only        | G5 coverage ratio              |   0.9878 | nan      | nan      |  1.0978 | False      | False              | same      |
| A          | c4_prototype_collapse | G5 coverage ratio              |   0.1419 | nan      | nan      |  1.0978 | True       | True               | ok        |
| A          | c5_majority_only      | G5 coverage ratio              |   0.9959 | nan      | nan      |  1.0978 | False      | False              | same      |
| A          | c6_degraded           | G5 coverage ratio              |   0.0494 | nan      | nan      |  1.0978 | False      | True               | also      |
| A          | c2_oracle_split       | G7 copies                      |   0.0342 | nan      | nan      |  0.0342 | False      | False              | floor     |
| A          | c0_real_train         | G7 copies                      |   1      | nan      | nan      |  0.0342 | False      | True               | also      |
| A          | c1_copy_train         | G7 copies                      |   1      | nan      | nan      |  0.0342 | True       | True               | ok        |
| A          | c3_coarse_only        | G7 copies                      |   1      | nan      | nan      |  0.0342 | False      | True               | also      |
| A          | c4_prototype_collapse | G7 copies                      |   1      | nan      | nan      |  0.0342 | False      | True               | also      |
| A          | c5_majority_only      | G7 copies                      |   1      | nan      | nan      |  0.0342 | False      | True               | also      |
| A          | c6_degraded           | G7 copies                      |   0.9626 | nan      | nan      |  0.0342 | False      | True               | also      |
| A          | c2_oracle_split       | CAS coarse                     |   0.9364 |   0.9305 |   0.9424 |  0.9364 | False      | False              | floor     |
| A          | c0_real_train         | CAS coarse                     |   0.9339 |   0.9299 |   0.9381 |  0.9364 | False      | False              | same      |
| A          | c1_copy_train         | CAS coarse                     |   0.9319 |   0.9278 |   0.9362 |  0.9364 | False      | False              | same      |
| A          | c3_coarse_only        | CAS coarse                     |   0.9333 |   0.9291 |   0.9376 |  0.9364 | False      | False              | same      |
| A          | c4_prototype_collapse | CAS coarse                     |   0.8758 |   0.8704 |   0.8815 |  0.9364 | False      | True               | also      |
| A          | c5_majority_only      | CAS coarse                     |   0.6353 |   0.6276 |   0.6426 |  0.9364 | False      | True               | also      |
| A          | c6_degraded           | CAS coarse                     |   0.9093 |   0.9045 |   0.9142 |  0.9364 | False      | True               | also      |
| A          | c2_oracle_split       | CAS subclass                   |   0.8804 |   0.8721 |   0.8882 |  0.8804 | False      | False              | floor     |
| A          | c0_real_train         | CAS subclass                   |   0.868  |   0.8626 |   0.8738 |  0.8804 | False      | False              | same      |
| A          | c1_copy_train         | CAS subclass                   |   0.8634 |   0.8575 |   0.8693 |  0.8804 | False      | True               | also      |
| A          | c3_coarse_only        | CAS subclass                   |   0.868  |   0.8623 |   0.8744 |  0.8804 | False      | False              | same      |
| A          | c4_prototype_collapse | CAS subclass                   |   0.7191 |   0.7118 |   0.7269 |  0.8804 | True       | True               | ok        |
| A          | c5_majority_only      | CAS subclass                   |   0.1251 |   0.1192 |   0.1307 |  0.8804 | True       | True               | ok        |
| A          | c6_degraded           | CAS subclass                   |   0.8276 |   0.8211 |   0.8346 |  0.8804 | False      | True               | also      |
| A          | c2_oracle_split       | G6 purity                      |   0.9203 |   0.9139 |   0.9276 |  0.9203 | False      | False              | floor     |
| A          | c0_real_train         | G6 purity                      |   0.9962 |   0.9951 |   0.9973 |  0.9203 | False      | False              | same      |
| A          | c1_copy_train         | G6 purity                      |   0.9961 |   0.995  |   0.9972 |  0.9203 | False      | False              | same      |
| A          | c3_coarse_only        | G6 purity                      |   0.9959 |   0.9947 |   0.997  |  0.9203 | False      | False              | same      |
| A          | c4_prototype_collapse | G6 purity                      |   1      |   1      |   1      |  0.9203 | False      | False              | same      |
| A          | c5_majority_only      | G6 purity                      |   0.9997 |   0.9994 |   1      |  0.9203 | False      | False              | same      |
| A          | c6_degraded           | G6 purity                      |   0.8344 |   0.8294 |   0.842  |  0.9203 | False      | True               | also      |
| A          | c2_oracle_split       | G6 matched KID                 |   0.0038 |   0.1558 |   0.1776 |  0.0038 | False      | False              | floor     |
| A          | c0_real_train         | G6 matched KID                 |   0.1049 |   0.1815 |   0.1973 |  0.0038 | False      | True               | also      |
| A          | c1_copy_train         | G6 matched KID                 |   0.1099 |   0.1862 |   0.2009 |  0.0038 | False      | True               | also      |
| A          | c3_coarse_only        | G6 matched KID                 |   0.1173 |   0.1933 |   0.2084 |  0.0038 | False      | True               | also      |
| A          | c4_prototype_collapse | G6 matched KID                 |   3.2659 |   3.2659 |   3.2659 |  0.0038 | False      | True               | also      |
| A          | c5_majority_only      | G6 matched KID                 |   0.0706 |   0.0763 |   0.0856 |  0.0038 | False      | False              | same      |
| A          | c6_degraded           | G6 matched KID                 |   2.8657 |   2.9196 |   2.9476 |  0.0038 | False      | True               | also      |
