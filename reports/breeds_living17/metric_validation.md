# Metric validation (controls x metrics)

Provenance: git `1e369aa5855d6e0603208710450ca2f503e4ad47-dirty`, seed 0, config `/nvme/h/eioannou/code/latent-subclass-generation/configs/metric_validation.yaml`, eval config `configs/eval_generation_breeds_living17.yaml`, label scheme `breeds_living17`. conflicting images (same photo under different fine labels) are left out of every split: {'train': 1032, 'val': 106, 'test': 77} (train / val / test).

Floor = c2_oracle_split (A), c2_oracle_real (B, set single_test_k5). Verdicts: ok = expected and clearly worse than the floor; MISSED = expected, not worse; also = worse though not expected; same = unchanged.

## Expected failures that were missed: 2

| use_case   | control        | metric   |      value |      floor |
|:-----------|:---------------|:---------|-----------:|-----------:|
| A          | c3_coarse_only | G3 TV    | 0.0516095  | 0.0438831  |
| A          | c3_coarse_only | G3 KL    | 0.00809937 | 0.00697818 |

## Ceiling: what real images score

E1 and B1 are bounded by the fine evaluator's accuracy on real test images, 0.895 (the B1 row uses train images, which the evaluator has seen). G7 is the rate of unseen real images, a reference and not a bound.

| use_case   | metric                         | better   |   value | control         |
|:-----------|:-------------------------------|:---------|--------:|:----------------|
| A          | G1 FID                         | lower    | 13.3109 | c0_real_train   |
| A          | G1 KID                         | lower    |  0.0002 | c0_real_train   |
| A          | G1 recall                      | higher   |  0.7725 | c0_real_train   |
| A          | G2 make acc                    | higher   |  0.9821 | c2_oracle_split |
| A          | G2 prevalence TV               | lower    |  0.0136 | c2_oracle_split |
| A          | G3 TV                          | lower    |  0.0439 | c2_oracle_split |
| A          | G3 KL                          | lower    |  0.007  | c2_oracle_split |
| A          | G4 covered                     | higher   |  1      | c2_oracle_split |
| A          | G4 rare covered                | higher   |  1      | c2_oracle_split |
| A          | G5 excess KID                  | lower    | -0.1048 | c2_oracle_split |
| A          | G5 KID ratio (ill-conditioned) | lower    |  0.085  | c2_oracle_split |
| A          | G5 coverage ratio              | higher   |  1.0959 | c2_oracle_split |
| A          | G7 copies                      | lower    |  0.0361 | c2_oracle_split |
| A          | CAS coarse                     | higher   |  0.9739 | c0_real_train   |
| A          | CAS subclass                   | higher   |  0.862  | c0_real_train   |
| A          | G6 purity                      | higher   |  0.9052 | c2_oracle_split |
| A          | G6 matched KID                 | lower    | -0.0009 | c2_oracle_split |

## All controls

| use_case   | control               | metric                         |    value |       lo |       hi |   floor | expected   | worse_than_floor   | verdict   |
|:-----------|:----------------------|:-------------------------------|---------:|---------:|---------:|--------:|:-----------|:-------------------|:----------|
| A          | c2_oracle_split       | G1 FID                         |  21.426  | nan      | nan      | 21.426  | False      | False              | floor     |
| A          | c0_real_train         | G1 FID                         |  13.3109 | nan      | nan      | 21.426  | False      | False              | same      |
| A          | c1_copy_train         | G1 FID                         |  13.1154 | nan      | nan      | 21.426  | False      | False              | same      |
| A          | c3_coarse_only        | G1 FID                         |  12.8672 | nan      | nan      | 21.426  | False      | False              | same      |
| A          | c4_prototype_collapse | G1 FID                         |  89.9465 | nan      | nan      | 21.426  | False      | True               | also      |
| A          | c5_majority_only      | G1 FID                         |  55.3076 | nan      | nan      | 21.426  | False      | True               | also      |
| A          | c6_degraded           | G1 FID                         |  65.8193 | nan      | nan      | 21.426  | True       | True               | ok        |
| A          | c2_oracle_split       | G1 KID                         |  -0.0001 | nan      | nan      | -0.0001 | False      | False              | floor     |
| A          | c0_real_train         | G1 KID                         |   0.0002 | nan      | nan      | -0.0001 | False      | True               | also      |
| A          | c1_copy_train         | G1 KID                         |   0.0002 | nan      | nan      | -0.0001 | False      | True               | also      |
| A          | c3_coarse_only        | G1 KID                         |   0.0002 | nan      | nan      | -0.0001 | False      | True               | also      |
| A          | c4_prototype_collapse | G1 KID                         |   0.0089 | nan      | nan      | -0.0001 | False      | True               | also      |
| A          | c5_majority_only      | G1 KID                         |   0.0048 | nan      | nan      | -0.0001 | False      | True               | also      |
| A          | c6_degraded           | G1 KID                         |   0.0339 | nan      | nan      | -0.0001 | True       | True               | ok        |
| A          | c2_oracle_split       | G1 recall                      |   0.8187 | nan      | nan      |  0.8187 | False      | False              | floor     |
| A          | c0_real_train         | G1 recall                      |   0.7725 | nan      | nan      |  0.8187 | False      | False              | same      |
| A          | c1_copy_train         | G1 recall                      |   0.7719 | nan      | nan      |  0.8187 | False      | False              | same      |
| A          | c3_coarse_only        | G1 recall                      |   0.7713 | nan      | nan      |  0.8187 | False      | False              | same      |
| A          | c4_prototype_collapse | G1 recall                      |   0      | nan      | nan      |  0.8187 | True       | True               | ok        |
| A          | c5_majority_only      | G1 recall                      |   0.3999 | nan      | nan      |  0.8187 | False      | True               | also      |
| A          | c6_degraded           | G1 recall                      |   0.7069 | nan      | nan      |  0.8187 | False      | False              | same      |
| A          | c2_oracle_split       | G2 make acc                    |   0.9821 |   0.9753 |   0.9881 |  0.9821 | False      | False              | floor     |
| A          | c0_real_train         | G2 make acc                    |   0.9994 |   0.9985 |   1      |  0.9821 | False      | False              | same      |
| A          | c1_copy_train         | G2 make acc                    |   0.9994 |   0.9985 |   1      |  0.9821 | False      | False              | same      |
| A          | c3_coarse_only        | G2 make acc                    |   0.9988 |   0.9976 |   0.9997 |  0.9821 | False      | False              | same      |
| A          | c4_prototype_collapse | G2 make acc                    |   1      |   1      |   1      |  0.9821 | False      | False              | same      |
| A          | c5_majority_only      | G2 make acc                    |   0.999  |   0.9978 |   1      |  0.9821 | False      | False              | same      |
| A          | c6_degraded           | G2 make acc                    |   0.8866 |   0.8759 |   0.8972 |  0.9821 | False      | True               | also      |
| A          | c2_oracle_split       | G2 prevalence TV               |   0.0136 | nan      | nan      |  0.0136 | False      | False              | floor     |
| A          | c0_real_train         | G2 prevalence TV               |   0.0358 | nan      | nan      |  0.0136 | False      | True               | also      |
| A          | c1_copy_train         | G2 prevalence TV               |   0.0006 | nan      | nan      |  0.0136 | False      | False              | same      |
| A          | c3_coarse_only        | G2 prevalence TV               |   0.0012 | nan      | nan      |  0.0136 | False      | False              | same      |
| A          | c4_prototype_collapse | G2 prevalence TV               |   0      | nan      | nan      |  0.0136 | False      | False              | same      |
| A          | c5_majority_only      | G2 prevalence TV               |   0.0006 | nan      | nan      |  0.0136 | False      | False              | same      |
| A          | c6_degraded           | G2 prevalence TV               |   0.0376 | nan      | nan      |  0.0136 | False      | True               | also      |
| A          | c2_oracle_split       | G3 TV                          |   0.0439 | nan      | nan      |  0.0439 | False      | False              | floor     |
| A          | c0_real_train         | G3 TV                          |   0.054  | nan      | nan      |  0.0439 | False      | False              | same      |
| A          | c1_copy_train         | G3 TV                          |   0.0457 | nan      | nan      |  0.0439 | False      | False              | same      |
| A          | c3_coarse_only        | G3 TV                          |   0.0516 | nan      | nan      |  0.0439 | True       | False              | MISSED    |
| A          | c4_prototype_collapse | G3 TV                          |   0.057  | nan      | nan      |  0.0439 | False      | True               | also      |
| A          | c5_majority_only      | G3 TV                          |   0.7415 | nan      | nan      |  0.0439 | True       | True               | ok        |
| A          | c6_degraded           | G3 TV                          |   0.0979 | nan      | nan      |  0.0439 | False      | True               | also      |
| A          | c2_oracle_split       | G3 KL                          |   0.007  | nan      | nan      |  0.007  | False      | False              | floor     |
| A          | c0_real_train         | G3 KL                          |   0.0088 | nan      | nan      |  0.007  | False      | True               | also      |
| A          | c1_copy_train         | G3 KL                          |   0.0064 | nan      | nan      |  0.007  | False      | False              | same      |
| A          | c3_coarse_only        | G3 KL                          |   0.0081 | nan      | nan      |  0.007  | True       | False              | MISSED    |
| A          | c4_prototype_collapse | G3 KL                          |   0.009  | nan      | nan      |  0.007  | False      | True               | also      |
| A          | c5_majority_only      | G3 KL                          |   2.4849 | nan      | nan      |  0.007  | True       | True               | ok        |
| A          | c6_degraded           | G3 KL                          |   0.0297 | nan      | nan      |  0.007  | False      | True               | also      |
| A          | c2_oracle_split       | G4 covered                     |   1      | nan      | nan      |  1      | False      | False              | floor     |
| A          | c0_real_train         | G4 covered                     |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c1_copy_train         | G4 covered                     |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c3_coarse_only        | G4 covered                     |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c4_prototype_collapse | G4 covered                     |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c5_majority_only      | G4 covered                     |   0.2647 | nan      | nan      |  1      | True       | True               | ok        |
| A          | c6_degraded           | G4 covered                     |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c2_oracle_split       | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | floor     |
| A          | c0_real_train         | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c1_copy_train         | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c3_coarse_only        | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c4_prototype_collapse | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c5_majority_only      | G4 rare covered                |   0.0833 | nan      | nan      |  1      | True       | True               | ok        |
| A          | c6_degraded           | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c2_oracle_split       | G5 excess KID                  |  -0.1048 |  -0.1265 |  -0.0793 | -0.1048 | False      | False              | floor     |
| A          | c0_real_train         | G5 excess KID                  |  -0.0089 |  -0.0177 |   0.0151 | -0.1048 | False      | True               | also      |
| A          | c1_copy_train         | G5 excess KID                  |   0.0068 |  -0.0057 |   0.0259 | -0.1048 | False      | True               | also      |
| A          | c3_coarse_only        | G5 excess KID                  |  -0.0085 |  -0.0271 |   0.0064 | -0.1048 | False      | True               | also      |
| A          | c4_prototype_collapse | G5 excess KID                  |   2.5968 |   2.5842 |   2.6102 | -0.1048 | True       | True               | ok        |
| A          | c5_majority_only      | G5 excess KID                  |   0.0099 |  -0.008  |   0.0145 | -0.1048 | False      | True               | also      |
| A          | c6_degraded           | G5 excess KID                  |   3.1141 |   3.097  |   3.1484 | -0.1048 | False      | True               | also      |
| A          | c2_oracle_split       | G5 KID ratio (ill-conditioned) |   0.085  | nan      | nan      |  0.085  | False      | False              | floor     |
| A          | c0_real_train         | G5 KID ratio (ill-conditioned) |   1.088  | nan      | nan      |  0.085  | False      | True               | also      |
| A          | c1_copy_train         | G5 KID ratio (ill-conditioned) |   1.2141 | nan      | nan      |  0.085  | False      | True               | also      |
| A          | c3_coarse_only        | G5 KID ratio (ill-conditioned) |   0.9566 | nan      | nan      |  0.085  | False      | True               | also      |
| A          | c4_prototype_collapse | G5 KID ratio (ill-conditioned) |  40.0001 | nan      | nan      |  0.085  | False      | True               | also      |
| A          | c5_majority_only      | G5 KID ratio (ill-conditioned) |   1.2999 | nan      | nan      |  0.085  | False      | True               | also      |
| A          | c6_degraded           | G5 KID ratio (ill-conditioned) | 116.134  | nan      | nan      |  0.085  | False      | True               | also      |
| A          | c2_oracle_split       | G5 coverage ratio              |   1.0959 | nan      | nan      |  1.0959 | False      | False              | floor     |
| A          | c0_real_train         | G5 coverage ratio              |   1.0144 | nan      | nan      |  1.0959 | False      | False              | same      |
| A          | c1_copy_train         | G5 coverage ratio              |   0.9786 | nan      | nan      |  1.0959 | False      | False              | same      |
| A          | c3_coarse_only        | G5 coverage ratio              |   1.0139 | nan      | nan      |  1.0959 | False      | False              | same      |
| A          | c4_prototype_collapse | G5 coverage ratio              |   0.1422 | nan      | nan      |  1.0959 | True       | True               | ok        |
| A          | c5_majority_only      | G5 coverage ratio              |   0.9845 | nan      | nan      |  1.0959 | False      | False              | same      |
| A          | c6_degraded           | G5 coverage ratio              |   0.0229 | nan      | nan      |  1.0959 | False      | True               | also      |
| A          | c2_oracle_split       | G7 copies                      |   0.0361 | nan      | nan      |  0.0361 | False      | False              | floor     |
| A          | c0_real_train         | G7 copies                      |   1      | nan      | nan      |  0.0361 | False      | True               | also      |
| A          | c1_copy_train         | G7 copies                      |   1      | nan      | nan      |  0.0361 | True       | True               | ok        |
| A          | c3_coarse_only        | G7 copies                      |   1      | nan      | nan      |  0.0361 | False      | True               | also      |
| A          | c4_prototype_collapse | G7 copies                      |   1      | nan      | nan      |  0.0361 | False      | True               | also      |
| A          | c5_majority_only      | G7 copies                      |   1      | nan      | nan      |  0.0361 | False      | True               | also      |
| A          | c6_degraded           | G7 copies                      |   0.9621 | nan      | nan      |  0.0361 | False      | True               | also      |
| A          | c2_oracle_split       | CAS coarse                     |   0.9721 |   0.9645 |   0.9795 |  0.9721 | False      | False              | floor     |
| A          | c0_real_train         | CAS coarse                     |   0.9739 |   0.9683 |   0.9795 |  0.9721 | False      | False              | same      |
| A          | c1_copy_train         | CAS coarse                     |   0.9737 |   0.9682 |   0.9791 |  0.9721 | False      | False              | same      |
| A          | c3_coarse_only        | CAS coarse                     |   0.9718 |   0.9662 |   0.9771 |  0.9721 | False      | False              | same      |
| A          | c4_prototype_collapse | CAS coarse                     |   0.9481 |   0.9411 |   0.9558 |  0.9721 | False      | True               | also      |
| A          | c5_majority_only      | CAS coarse                     |   0.9153 |   0.9067 |   0.9247 |  0.9721 | False      | True               | also      |
| A          | c6_degraded           | CAS coarse                     |   0.9613 |   0.955  |   0.9676 |  0.9721 | False      | False              | same      |
| A          | c2_oracle_split       | CAS subclass                   |   0.8747 |   0.8586 |   0.8896 |  0.8747 | False      | False              | floor     |
| A          | c0_real_train         | CAS subclass                   |   0.862  |   0.8504 |   0.8747 |  0.8747 | False      | False              | same      |
| A          | c1_copy_train         | CAS subclass                   |   0.8607 |   0.8496 |   0.8724 |  0.8747 | False      | False              | same      |
| A          | c3_coarse_only        | CAS subclass                   |   0.8583 |   0.8466 |   0.8706 |  0.8747 | False      | False              | same      |
| A          | c4_prototype_collapse | CAS subclass                   |   0.7226 |   0.7082 |   0.7374 |  0.8747 | True       | True               | ok        |
| A          | c5_majority_only      | CAS subclass                   |   0.2537 |   0.2396 |   0.2685 |  0.8747 | True       | True               | ok        |
| A          | c6_degraded           | CAS subclass                   |   0.8018 |   0.7886 |   0.8148 |  0.8747 | False      | True               | also      |
| A          | c2_oracle_split       | G6 purity                      |   0.9052 |   0.8911 |   0.9181 |  0.9052 | False      | False              | floor     |
| A          | c0_real_train         | G6 purity                      |   0.9922 |   0.9891 |   0.9948 |  0.9052 | False      | False              | same      |
| A          | c1_copy_train         | G6 purity                      |   0.9893 |   0.9858 |   0.9925 |  0.9052 | False      | False              | same      |
| A          | c3_coarse_only        | G6 purity                      |   0.9918 |   0.9884 |   0.9947 |  0.9052 | False      | False              | same      |
| A          | c4_prototype_collapse | G6 purity                      |   1      |   1      |   1      |  0.9052 | False      | False              | same      |
| A          | c5_majority_only      | G6 purity                      |   0.9961 |   0.9939 |   0.9979 |  0.9052 | False      | False              | same      |
| A          | c6_degraded           | G6 purity                      |   0.8472 |   0.8376 |   0.8599 |  0.9052 | False      | True               | also      |
| A          | c2_oracle_split       | G6 matched KID                 |  -0.0009 |   0.1233 |   0.1601 | -0.0009 | False      | False              | floor     |
| A          | c0_real_train         | G6 matched KID                 |   0.098  |   0.1596 |   0.1816 | -0.0009 | False      | False              | same      |
| A          | c1_copy_train         | G6 matched KID                 |   0.1114 |   0.1703 |   0.1963 | -0.0009 | False      | True               | also      |
| A          | c3_coarse_only        | G6 matched KID                 |   0.0911 |   0.1521 |   0.1743 | -0.0009 | False      | False              | same      |
| A          | c4_prototype_collapse | G6 matched KID                 |   2.6985 |   2.6985 |   2.6985 | -0.0009 | False      | True               | also      |
| A          | c5_majority_only      | G6 matched KID                 |   0.1189 |   0.1274 |   0.1475 | -0.0009 | False      | False              | same      |
| A          | c6_degraded           | G6 matched KID                 |   3.2658 |   3.3009 |   3.3555 | -0.0009 | False      | True               | also      |
