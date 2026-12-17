# Metric validation (controls x metrics)

Provenance: git `1e369aa5855d6e0603208710450ca2f503e4ad47-dirty`, seed 0, config `/nvme/h/eioannou/code/latent-subclass-generation/configs/metric_validation.yaml`, eval config `configs/eval_generation_cifar100.yaml`, label scheme `cifar100`. conflicting images (same photo under different fine labels) are left out of every split: {'train': 68, 'val': 5, 'test': 17} (train / val / test).

Floor = c2_oracle_split (A), c2_oracle_real (B, set single_test_k5). Verdicts: ok = expected and clearly worse than the floor; MISSED = expected, not worse; also = worse though not expected; same = unchanged.

## Expected failures that were missed: 0

none

## Ceiling: what real images score

E1 and B1 are bounded by the fine evaluator's accuracy on real test images, 0.884 (the B1 row uses train images, which the evaluator has seen). G7 is the rate of unseen real images, a reference and not a bound.

| use_case   | metric                         | better   |   value | control         |
|:-----------|:-------------------------------|:---------|--------:|:----------------|
| A          | G1 FID                         | lower    |  6.031  | c0_real_train   |
| A          | G1 KID                         | lower    |  0      | c0_real_train   |
| A          | G1 recall                      | higher   |  0.7745 | c0_real_train   |
| A          | G2 make acc                    | higher   |  0.9347 | c2_oracle_split |
| A          | G2 prevalence TV               | lower    |  0.0113 | c2_oracle_split |
| A          | G3 TV                          | lower    |  0.0232 | c2_oracle_split |
| A          | G3 KL                          | lower    |  0.0021 | c2_oracle_split |
| A          | G4 covered                     | higher   |  1      | c2_oracle_split |
| A          | G4 rare covered                | higher   |  1      | c2_oracle_split |
| A          | G5 excess KID                  | lower    | -0.004  | c2_oracle_split |
| A          | G5 KID ratio (ill-conditioned) | lower    |  7.6559 | c2_oracle_split |
| A          | G5 coverage ratio              | higher   |  1.0082 | c2_oracle_split |
| A          | G7 copies                      | lower    |  0.7135 | c2_oracle_split |
| A          | CAS coarse                     | higher   |  0.8981 | c0_real_train   |
| A          | CAS subclass                   | higher   |  0.8319 | c0_real_train   |
| A          | G6 purity                      | higher   |  0.9274 | c2_oracle_split |
| A          | G6 matched KID                 | lower    | -0.0059 | c2_oracle_split |
| B          | B1 hit rate                    | higher   |  0.9991 | c2_oracle_real  |
| B          | B2 KID vs T                    | lower    |  0.0028 | c2_oracle_real  |
| B          | B2 coverage vs T               | higher   |  0.3854 | c2_oracle_real  |
| B          | B3 ratio to S                  | lower    |  1.0031 | c2_oracle_real  |
| B          | B4 diversity ratio             | higher   |  1.0021 | c2_oracle_real  |

## All controls

| use_case   | control               | metric                         |     value |       lo |       hi |   floor | expected   | worse_than_floor   | verdict   |
|:-----------|:----------------------|:-------------------------------|----------:|---------:|---------:|--------:|:-----------|:-------------------|:----------|
| A          | c2_oracle_split       | G1 FID                         |   11.9377 | nan      | nan      | 11.9377 | False      | False              | floor     |
| A          | c0_real_train         | G1 FID                         |    6.031  | nan      | nan      | 11.9377 | False      | False              | same      |
| A          | c1_copy_train         | G1 FID                         |    6.6324 | nan      | nan      | 11.9377 | False      | False              | same      |
| A          | c3_coarse_only        | G1 FID                         |    6.695  | nan      | nan      | 11.9377 | False      | False              | same      |
| A          | c4_prototype_collapse | G1 FID                         |  156.165  | nan      | nan      | 11.9377 | False      | True               | also      |
| A          | c5_majority_only      | G1 FID                         |   21.3711 | nan      | nan      | 11.9377 | False      | True               | also      |
| A          | c6_degraded           | G1 FID                         |  256.372  | nan      | nan      | 11.9377 | True       | True               | ok        |
| A          | c2_oracle_split       | G1 KID                         |   -0      | nan      | nan      | -0      | False      | False              | floor     |
| A          | c0_real_train         | G1 KID                         |    0      | nan      | nan      | -0      | False      | False              | same      |
| A          | c1_copy_train         | G1 KID                         |    0      | nan      | nan      | -0      | False      | False              | same      |
| A          | c3_coarse_only        | G1 KID                         |   -0      | nan      | nan      | -0      | False      | False              | same      |
| A          | c4_prototype_collapse | G1 KID                         |    0.0041 | nan      | nan      | -0      | False      | True               | also      |
| A          | c5_majority_only      | G1 KID                         |    0.0016 | nan      | nan      | -0      | False      | True               | also      |
| A          | c6_degraded           | G1 KID                         |    0.3294 | nan      | nan      | -0      | True       | True               | ok        |
| A          | c2_oracle_split       | G1 recall                      |    0.7823 | nan      | nan      |  0.7823 | False      | False              | floor     |
| A          | c0_real_train         | G1 recall                      |    0.7745 | nan      | nan      |  0.7823 | False      | False              | same      |
| A          | c1_copy_train         | G1 recall                      |    0.7601 | nan      | nan      |  0.7823 | False      | False              | same      |
| A          | c3_coarse_only        | G1 recall                      |    0.7619 | nan      | nan      |  0.7823 | False      | False              | same      |
| A          | c4_prototype_collapse | G1 recall                      |    0      | nan      | nan      |  0.7823 | True       | True               | ok        |
| A          | c5_majority_only      | G1 recall                      |    0.5251 | nan      | nan      |  0.7823 | False      | True               | also      |
| A          | c6_degraded           | G1 recall                      |    0.0013 | nan      | nan      |  0.7823 | False      | True               | also      |
| A          | c2_oracle_split       | G2 make acc                    |    0.9347 |   0.9275 |   0.9417 |  0.9347 | False      | False              | floor     |
| A          | c0_real_train         | G2 make acc                    |    0.9989 |   0.9982 |   0.9995 |  0.9347 | False      | False              | same      |
| A          | c1_copy_train         | G2 make acc                    |    0.9995 |   0.999  |   0.9999 |  0.9347 | False      | False              | same      |
| A          | c3_coarse_only        | G2 make acc                    |    0.9991 |   0.9984 |   0.9996 |  0.9347 | False      | False              | same      |
| A          | c4_prototype_collapse | G2 make acc                    |    1      |   1      |   1      |  0.9347 | False      | False              | same      |
| A          | c5_majority_only      | G2 make acc                    |    0.9983 |   0.9974 |   0.9991 |  0.9347 | False      | False              | same      |
| A          | c6_degraded           | G2 make acc                    |    0.1583 |   0.1523 |   0.1639 |  0.9347 | False      | True               | also      |
| A          | c2_oracle_split       | G2 prevalence TV               |    0.0113 | nan      | nan      |  0.0113 | False      | False              | floor     |
| A          | c0_real_train         | G2 prevalence TV               |    0.0123 | nan      | nan      |  0.0113 | False      | False              | same      |
| A          | c1_copy_train         | G2 prevalence TV               |    0.0003 | nan      | nan      |  0.0113 | False      | False              | same      |
| A          | c3_coarse_only        | G2 prevalence TV               |    0.0007 | nan      | nan      |  0.0113 | False      | False              | same      |
| A          | c4_prototype_collapse | G2 prevalence TV               |    0      | nan      | nan      |  0.0113 | False      | False              | same      |
| A          | c5_majority_only      | G2 prevalence TV               |    0.0007 | nan      | nan      |  0.0113 | False      | False              | same      |
| A          | c6_degraded           | G2 prevalence TV               |    0.568  | nan      | nan      |  0.0113 | False      | True               | also      |
| A          | c2_oracle_split       | G3 TV                          |    0.0232 | nan      | nan      |  0.0232 | False      | False              | floor     |
| A          | c0_real_train         | G3 TV                          |    0.0317 | nan      | nan      |  0.0232 | False      | True               | also      |
| A          | c1_copy_train         | G3 TV                          |    0.0323 | nan      | nan      |  0.0232 | False      | True               | also      |
| A          | c3_coarse_only        | G3 TV                          |    0.0363 | nan      | nan      |  0.0232 | True       | True               | ok        |
| A          | c4_prototype_collapse | G3 TV                          |    0.0408 | nan      | nan      |  0.0232 | False      | True               | also      |
| A          | c5_majority_only      | G3 TV                          |    0.799  | nan      | nan      |  0.0232 | True       | True               | ok        |
| A          | c6_degraded           | G3 TV                          |    0.3926 | nan      | nan      |  0.0232 | False      | True               | also      |
| A          | c2_oracle_split       | G3 KL                          |    0.0021 | nan      | nan      |  0.0021 | False      | False              | floor     |
| A          | c0_real_train         | G3 KL                          |    0.003  | nan      | nan      |  0.0021 | False      | True               | also      |
| A          | c1_copy_train         | G3 KL                          |    0.003  | nan      | nan      |  0.0021 | False      | True               | also      |
| A          | c3_coarse_only        | G3 KL                          |    0.0044 | nan      | nan      |  0.0021 | True       | True               | ok        |
| A          | c4_prototype_collapse | G3 KL                          |    0.005  | nan      | nan      |  0.0021 | False      | True               | also      |
| A          | c5_majority_only      | G3 KL                          |    3.3339 | nan      | nan      |  0.0021 | True       | True               | ok        |
| A          | c6_degraded           | G3 KL                          |    0.5264 | nan      | nan      |  0.0021 | False      | True               | also      |
| A          | c2_oracle_split       | G4 covered                     |    1      | nan      | nan      |  1      | False      | False              | floor     |
| A          | c0_real_train         | G4 covered                     |    1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c1_copy_train         | G4 covered                     |    1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c3_coarse_only        | G4 covered                     |    1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c4_prototype_collapse | G4 covered                     |    1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c5_majority_only      | G4 covered                     |    0.2    | nan      | nan      |  1      | True       | True               | ok        |
| A          | c6_degraded           | G4 covered                     |    0.3    | nan      | nan      |  1      | False      | True               | also      |
| A          | c2_oracle_split       | G4 rare covered                |    1      | nan      | nan      |  1      | False      | False              | floor     |
| A          | c0_real_train         | G4 rare covered                |    1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c1_copy_train         | G4 rare covered                |    1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c3_coarse_only        | G4 rare covered                |    1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c4_prototype_collapse | G4 rare covered                |    1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c5_majority_only      | G4 rare covered                |    0.2    | nan      | nan      |  1      | True       | True               | ok        |
| A          | c6_degraded           | G4 rare covered                |    0.3    | nan      | nan      |  1      | False      | True               | also      |
| A          | c2_oracle_split       | G5 excess KID                  |   -0.004  |  -0.0104 |   0.0057 | -0.004  | False      | False              | floor     |
| A          | c0_real_train         | G5 excess KID                  |   -0      |  -0.0026 |   0.005  | -0.004  | False      | False              | same      |
| A          | c1_copy_train         | G5 excess KID                  |    0.004  |   0.002  |   0.0104 | -0.004  | False      | False              | same      |
| A          | c3_coarse_only        | G5 excess KID                  |    0.0078 |   0.0037 |   0.0114 | -0.004  | False      | False              | same      |
| A          | c4_prototype_collapse | G5 excess KID                  |    2.4999 |   2.4949 |   2.5008 | -0.004  | True       | True               | ok        |
| A          | c5_majority_only      | G5 excess KID                  |    0.0069 |   0.0057 |   0.0097 | -0.004  | False      | True               | also      |
| A          | c6_degraded           | G5 excess KID                  |    2.8738 |   2.7995 |   2.9749 | -0.004  | False      | True               | also      |
| A          | c2_oracle_split       | G5 KID ratio (ill-conditioned) |    7.6559 | nan      | nan      |  7.6559 | False      | False              | floor     |
| A          | c0_real_train         | G5 KID ratio (ill-conditioned) |   -6.7533 | nan      | nan      |  7.6559 | False      | False              | same      |
| A          | c1_copy_train         | G5 KID ratio (ill-conditioned) |   -2.6123 | nan      | nan      |  7.6559 | False      | False              | same      |
| A          | c3_coarse_only        | G5 KID ratio (ill-conditioned) |    0.5814 | nan      | nan      |  7.6559 | False      | False              | same      |
| A          | c4_prototype_collapse | G5 KID ratio (ill-conditioned) | -153.794  | nan      | nan      |  7.6559 | False      | False              | same      |
| A          | c5_majority_only      | G5 KID ratio (ill-conditioned) |    0.1607 | nan      | nan      |  7.6559 | False      | False              | same      |
| A          | c6_degraded           | G5 KID ratio (ill-conditioned) | -174.943  | nan      | nan      |  7.6559 | False      | False              | same      |
| A          | c2_oracle_split       | G5 coverage ratio              |    1.0082 | nan      | nan      |  1.0082 | False      | False              | floor     |
| A          | c0_real_train         | G5 coverage ratio              |    0.9976 | nan      | nan      |  1.0082 | False      | False              | same      |
| A          | c1_copy_train         | G5 coverage ratio              |    0.9785 | nan      | nan      |  1.0082 | False      | False              | same      |
| A          | c3_coarse_only        | G5 coverage ratio              |    0.9759 | nan      | nan      |  1.0082 | False      | False              | same      |
| A          | c4_prototype_collapse | G5 coverage ratio              |    0.0648 | nan      | nan      |  1.0082 | True       | True               | ok        |
| A          | c5_majority_only      | G5 coverage ratio              |    0.991  | nan      | nan      |  1.0082 | False      | False              | same      |
| A          | c6_degraded           | G5 coverage ratio              |    0.0119 | nan      | nan      |  1.0082 | False      | True               | also      |
| A          | c2_oracle_split       | G7 copies                      |    0.7135 | nan      | nan      |  0.7135 | False      | False              | floor     |
| A          | c0_real_train         | G7 copies                      |    1      | nan      | nan      |  0.7135 | False      | True               | also      |
| A          | c1_copy_train         | G7 copies                      |    1      | nan      | nan      |  0.7135 | True       | True               | ok        |
| A          | c3_coarse_only        | G7 copies                      |    1      | nan      | nan      |  0.7135 | False      | True               | also      |
| A          | c4_prototype_collapse | G7 copies                      |    1      | nan      | nan      |  0.7135 | False      | True               | also      |
| A          | c5_majority_only      | G7 copies                      |    1      | nan      | nan      |  0.7135 | False      | True               | also      |
| A          | c6_degraded           | G7 copies                      |    0.0033 | nan      | nan      |  0.7135 | False      | False              | same      |
| A          | c2_oracle_split       | CAS coarse                     |    0.8869 |   0.8778 |   0.8953 |  0.8869 | False      | False              | floor     |
| A          | c0_real_train         | CAS coarse                     |    0.8981 |   0.8923 |   0.9034 |  0.8869 | False      | False              | same      |
| A          | c1_copy_train         | CAS coarse                     |    0.8988 |   0.8926 |   0.9048 |  0.8869 | False      | False              | same      |
| A          | c3_coarse_only        | CAS coarse                     |    0.8988 |   0.8928 |   0.9039 |  0.8869 | False      | False              | same      |
| A          | c4_prototype_collapse | CAS coarse                     |    0.7627 |   0.7543 |   0.7699 |  0.8869 | False      | True               | also      |
| A          | c5_majority_only      | CAS coarse                     |    0.5962 |   0.5871 |   0.6045 |  0.8869 | False      | True               | also      |
| A          | c6_degraded           | CAS coarse                     |    0.3886 |   0.3802 |   0.3963 |  0.8869 | False      | True               | also      |
| A          | c2_oracle_split       | CAS subclass                   |    0.8148 |   0.805  |   0.8246 |  0.8148 | False      | False              | floor     |
| A          | c0_real_train         | CAS subclass                   |    0.8319 |   0.825  |   0.8392 |  0.8148 | False      | False              | same      |
| A          | c1_copy_train         | CAS subclass                   |    0.8239 |   0.8168 |   0.8313 |  0.8148 | False      | False              | same      |
| A          | c3_coarse_only        | CAS subclass                   |    0.8291 |   0.8219 |   0.8363 |  0.8148 | False      | False              | same      |
| A          | c4_prototype_collapse | CAS subclass                   |    0.5008 |   0.4912 |   0.51   |  0.8148 | True       | True               | ok        |
| A          | c5_majority_only      | CAS subclass                   |    0.1917 |   0.1841 |   0.1989 |  0.8148 | True       | True               | ok        |
| A          | c6_degraded           | CAS subclass                   |    0.1791 |   0.1722 |   0.1857 |  0.8148 | False      | True               | also      |
| A          | c2_oracle_split       | G6 purity                      |    0.9274 |   0.9207 |   0.9337 |  0.9274 | False      | False              | floor     |
| A          | c0_real_train         | G6 purity                      |    0.9992 |   0.9987 |   0.9997 |  0.9274 | False      | False              | same      |
| A          | c1_copy_train         | G6 purity                      |    0.9995 |   0.999  |   0.9999 |  0.9274 | False      | False              | same      |
| A          | c3_coarse_only        | G6 purity                      |    0.9992 |   0.9987 |   0.9997 |  0.9274 | False      | False              | same      |
| A          | c4_prototype_collapse | G6 purity                      |    1      |   1      |   1      |  0.9274 | False      | False              | same      |
| A          | c5_majority_only      | G6 purity                      |    0.9993 |   0.9988 |   0.9998 |  0.9274 | False      | False              | same      |
| A          | c6_degraded           | G6 purity                      |    0.572  |   0.5672 |   0.5843 |  0.9274 | False      | True               | also      |
| A          | c2_oracle_split       | G6 matched KID                 |   -0.0059 |   0.0464 |   0.0586 | -0.0059 | False      | False              | floor     |
| A          | c0_real_train         | G6 matched KID                 |    0.0017 |   0.0278 |   0.0342 | -0.0059 | False      | False              | same      |
| A          | c1_copy_train         | G6 matched KID                 |    0.0071 |   0.0335 |   0.04   | -0.0059 | False      | False              | same      |
| A          | c3_coarse_only        | G6 matched KID                 |    0.0081 |   0.034  |   0.0413 | -0.0059 | False      | False              | same      |
| A          | c4_prototype_collapse | G6 matched KID                 |    2.497  |   2.497  |   2.497  | -0.0059 | False      | True               | also      |
| A          | c5_majority_only      | G6 matched KID                 |    0.0077 |   0.0109 |   0.016  | -0.0059 | False      | False              | same      |
| A          | c6_degraded           | G6 matched KID                 |    3.1209 |   3.1278 |   3.1525 | -0.0059 | False      | True               | also      |
| B          | c2_oracle_real        | B1 hit rate                    |    0.9991 |   0.9985 |   0.9996 |  0.9991 | False      | False              | floor     |
| B          | c1b_copy_support      | B1 hit rate                    |    0.8516 |   0.8399 |   0.8636 |  0.9991 | False      | True               | also      |
| B          | c1b_retrieve_nn       | B1 hit rate                    |    0.9485 |   0.9398 |   0.9571 |  0.9991 | False      | True               | also      |
| B          | c4_prototype_collapse | B1 hit rate                    |    1      |   1      |   1      |  0.9991 | False      | False              | same      |
| B          | c2_oracle_real        | B2 KID vs T                    |    0.0028 |  -0.0018 |   0.0078 |  0.0028 | False      | False              | floor     |
| B          | c1b_copy_support      | B2 KID vs T                    |    0.5    |   0.485  |   0.5177 |  0.0028 | True       | True               | ok        |
| B          | c1b_retrieve_nn       | B2 KID vs T                    |    0.2892 |   0.2709 |   0.3083 |  0.0028 | True       | True               | ok        |
| B          | c4_prototype_collapse | B2 KID vs T                    |    2.4987 |   2.4502 |   2.5465 |  0.0028 | False      | True               | also      |
| B          | c2_oracle_real        | B2 coverage vs T               |    0.3854 |   0.3783 |   0.3934 |  0.3854 | False      | False              | floor     |
| B          | c1b_copy_support      | B2 coverage vs T               |    0.2722 |   0.2639 |   0.2799 |  0.3854 | False      | True               | also      |
| B          | c1b_retrieve_nn       | B2 coverage vs T               |    0.4086 |   0.401  |   0.4169 |  0.3854 | False      | False              | same      |
| B          | c4_prototype_collapse | B2 coverage vs T               |    0.0598 |   0.0559 |   0.0641 |  0.3854 | False      | True               | also      |
| B          | c2_oracle_real        | B3 ratio to S                  |    1.0031 |   0.9994 |   1.0069 |  1.0031 | False      | False              | floor     |
| B          | c1b_copy_support      | B3 ratio to S                  |    2.1141 |   2.0996 |   2.1281 |  1.0031 | True       | True               | ok        |
| B          | c1b_retrieve_nn       | B3 ratio to S                  |    1.1571 |   1.1482 |   1.1669 |  1.0031 | True       | True               | ok        |
| B          | c4_prototype_collapse | B3 ratio to S                  |    1.1084 |   1.0943 |   1.1226 |  1.0031 | False      | True               | also      |
| B          | c2_oracle_real        | B4 diversity ratio             |    1.0021 |   0.9951 |   1.0095 |  1.0021 | False      | False              | floor     |
| B          | c1b_copy_support      | B4 diversity ratio             |    0.8131 |   0.8047 |   0.822  |  1.0021 | False      | True               | also      |
| B          | c1b_retrieve_nn       | B4 diversity ratio             |    0.792  |   0.7825 |   0.8004 |  1.0021 | False      | True               | also      |
| B          | c4_prototype_collapse | B4 diversity ratio             |    0      |   0      |   0      |  1.0021 | True       | True               | ok        |
