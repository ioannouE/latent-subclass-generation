# Metric validation (controls x metrics)

Provenance: git `1e369aa5855d6e0603208710450ca2f503e4ad47-dirty`, seed 0, config `/nvme/h/eioannou/code/latent-subclass-generation/configs/metric_validation.yaml`, eval config `configs/eval_generation_maskcon_new.yaml`, label scheme `maskcon_new`. conflicting images (same photo under different fine labels) are left out of every split: {'train': 98, 'val': 12, 'test': 101} (train / val / test).

Floor = c2_oracle_split (A), c2_oracle_real (B, set single_test_k5). Verdicts: ok = expected and clearly worse than the floor; MISSED = expected, not worse; also = worse though not expected; same = unchanged.

## Expected failures that were missed: 0

none

## Ceiling: what real images score

E1 and B1 are bounded by the fine evaluator's accuracy on real test images, 0.849 (the B1 row uses train images, which the evaluator has seen). G7 is the rate of unseen real images, a reference and not a bound.

| use_case   | metric                         | better   |   value | control         |
|:-----------|:-------------------------------|:---------|--------:|:----------------|
| A          | G1 FID                         | lower    |  2.809  | c0_real_train   |
| A          | G1 KID                         | lower    |  0      | c0_real_train   |
| A          | G1 recall                      | higher   |  0.7909 | c0_real_train   |
| A          | G2 make acc                    | higher   |  0.8551 | c2_oracle_split |
| A          | G2 prevalence TV               | lower    |  0.029  | c2_oracle_split |
| A          | G3 TV                          | lower    |  0.0493 | c2_oracle_split |
| A          | G3 KL                          | lower    |  0.0075 | c2_oracle_split |
| A          | G4 covered                     | higher   |  1      | c2_oracle_split |
| A          | G4 rare covered                | higher   |  1      | c2_oracle_split |
| A          | G5 excess KID                  | lower    |  0.0052 | c2_oracle_split |
| A          | G5 KID ratio (ill-conditioned) | lower    |  1.6892 | c2_oracle_split |
| A          | G5 coverage ratio              | higher   |  1.0302 | c2_oracle_split |
| A          | G7 copies                      | lower    |  0.1343 | c2_oracle_split |
| A          | CAS coarse                     | higher   |  0.9163 | c0_real_train   |
| A          | CAS subclass                   | higher   |  0.8731 | c0_real_train   |
| A          | G6 purity                      | higher   |  0.8916 | c2_oracle_split |
| A          | G6 matched KID                 | lower    |  0.0074 | c2_oracle_split |
| B          | B1 hit rate                    | higher   |  1      | c2_oracle_real  |
| B          | B2 KID vs T                    | lower    |  0.0019 | c2_oracle_real  |
| B          | B2 coverage vs T               | higher   |  0.6873 | c2_oracle_real  |
| B          | B3 ratio to S                  | lower    |  1.006  | c2_oracle_real  |
| B          | B4 diversity ratio             | higher   |  1.0247 | c2_oracle_real  |

## All controls

| use_case   | control               | metric                         |    value |       lo |       hi |   floor | expected   | worse_than_floor   | verdict   |
|:-----------|:----------------------|:-------------------------------|---------:|---------:|---------:|--------:|:-----------|:-------------------|:----------|
| A          | c2_oracle_split       | G1 FID                         |   4.9898 | nan      | nan      |  4.9898 | False      | False              | floor     |
| A          | c0_real_train         | G1 FID                         |   2.809  | nan      | nan      |  4.9898 | False      | False              | same      |
| A          | c1_copy_train         | G1 FID                         |   3.8829 | nan      | nan      |  4.9898 | False      | False              | same      |
| A          | c3_coarse_only        | G1 FID                         |   3.8478 | nan      | nan      |  4.9898 | False      | False              | same      |
| A          | c4_prototype_collapse | G1 FID                         |  39.1796 | nan      | nan      |  4.9898 | False      | True               | also      |
| A          | c5_majority_only      | G1 FID                         |  34.7668 | nan      | nan      |  4.9898 | False      | True               | also      |
| A          | c6_degraded           | G1 FID                         | 103.227  | nan      | nan      |  4.9898 | True       | True               | ok        |
| A          | c2_oracle_split       | G1 KID                         |   0      | nan      | nan      |  0      | False      | False              | floor     |
| A          | c0_real_train         | G1 KID                         |   0      | nan      | nan      |  0      | False      | False              | same      |
| A          | c1_copy_train         | G1 KID                         |   0      | nan      | nan      |  0      | False      | False              | same      |
| A          | c3_coarse_only        | G1 KID                         |  -0      | nan      | nan      |  0      | False      | False              | same      |
| A          | c4_prototype_collapse | G1 KID                         |   0.0024 | nan      | nan      |  0      | False      | True               | also      |
| A          | c5_majority_only      | G1 KID                         |   0.002  | nan      | nan      |  0      | False      | True               | also      |
| A          | c6_degraded           | G1 KID                         |   0.0934 | nan      | nan      |  0      | True       | True               | ok        |
| A          | c2_oracle_split       | G1 recall                      |   0.798  | nan      | nan      |  0.798  | False      | False              | floor     |
| A          | c0_real_train         | G1 recall                      |   0.7909 | nan      | nan      |  0.798  | False      | False              | same      |
| A          | c1_copy_train         | G1 recall                      |   0.7064 | nan      | nan      |  0.798  | False      | False              | same      |
| A          | c3_coarse_only        | G1 recall                      |   0.7112 | nan      | nan      |  0.798  | False      | False              | same      |
| A          | c4_prototype_collapse | G1 recall                      |   0      | nan      | nan      |  0.798  | True       | True               | ok        |
| A          | c5_majority_only      | G1 recall                      |   0.0447 | nan      | nan      |  0.798  | False      | True               | also      |
| A          | c6_degraded           | G1 recall                      |   0.0102 | nan      | nan      |  0.798  | False      | True               | also      |
| A          | c2_oracle_split       | G2 make acc                    |   0.8551 |   0.842  |   0.87   |  0.8551 | False      | False              | floor     |
| A          | c0_real_train         | G2 make acc                    |   0.999  |   0.9983 |   0.9996 |  0.8551 | False      | False              | same      |
| A          | c1_copy_train         | G2 make acc                    |   0.999  |   0.9984 |   0.9996 |  0.8551 | False      | False              | same      |
| A          | c3_coarse_only        | G2 make acc                    |   0.9993 |   0.9987 |   0.9997 |  0.8551 | False      | False              | same      |
| A          | c4_prototype_collapse | G2 make acc                    |   1      |   1      |   1      |  0.8551 | False      | False              | same      |
| A          | c5_majority_only      | G2 make acc                    |   1      |   1      |   1      |  0.8551 | False      | False              | same      |
| A          | c6_degraded           | G2 make acc                    |   0.3837 |   0.3725 |   0.3948 |  0.8551 | False      | True               | also      |
| A          | c2_oracle_split       | G2 prevalence TV               |   0.029  | nan      | nan      |  0.029  | False      | False              | floor     |
| A          | c0_real_train         | G2 prevalence TV               |   0.0016 | nan      | nan      |  0.029  | False      | False              | same      |
| A          | c1_copy_train         | G2 prevalence TV               |   0.0008 | nan      | nan      |  0.029  | False      | False              | same      |
| A          | c3_coarse_only        | G2 prevalence TV               |   0.0005 | nan      | nan      |  0.029  | False      | False              | same      |
| A          | c4_prototype_collapse | G2 prevalence TV               |   0      | nan      | nan      |  0.029  | False      | False              | same      |
| A          | c5_majority_only      | G2 prevalence TV               |   0      | nan      | nan      |  0.029  | False      | False              | same      |
| A          | c6_degraded           | G2 prevalence TV               |   0.2304 | nan      | nan      |  0.029  | False      | True               | also      |
| A          | c2_oracle_split       | G3 TV                          |   0.0493 | nan      | nan      |  0.0493 | False      | False              | floor     |
| A          | c0_real_train         | G3 TV                          |   0.011  | nan      | nan      |  0.0493 | False      | False              | same      |
| A          | c1_copy_train         | G3 TV                          |   0.0544 | nan      | nan      |  0.0493 | False      | False              | same      |
| A          | c3_coarse_only        | G3 TV                          |   0.0724 | nan      | nan      |  0.0493 | True       | True               | ok        |
| A          | c4_prototype_collapse | G3 TV                          |   0.0598 | nan      | nan      |  0.0493 | False      | False              | same      |
| A          | c5_majority_only      | G3 TV                          |   0.9265 | nan      | nan      |  0.0493 | True       | True               | ok        |
| A          | c6_degraded           | G3 TV                          |   0.4966 | nan      | nan      |  0.0493 | False      | True               | also      |
| A          | c2_oracle_split       | G3 KL                          |   0.0075 | nan      | nan      |  0.0075 | False      | False              | floor     |
| A          | c0_real_train         | G3 KL                          |   0.0005 | nan      | nan      |  0.0075 | False      | False              | same      |
| A          | c1_copy_train         | G3 KL                          |   0.0096 | nan      | nan      |  0.0075 | False      | True               | also      |
| A          | c3_coarse_only        | G3 KL                          |   0.0168 | nan      | nan      |  0.0075 | True       | True               | ok        |
| A          | c4_prototype_collapse | G3 KL                          |   0.0112 | nan      | nan      |  0.0075 | False      | True               | also      |
| A          | c5_majority_only      | G3 KL                          |   3.2728 | nan      | nan      |  0.0075 | True       | True               | ok        |
| A          | c6_degraded           | G3 KL                          |   0.8663 | nan      | nan      |  0.0075 | False      | True               | also      |
| A          | c2_oracle_split       | G4 covered                     |   1      | nan      | nan      |  1      | False      | False              | floor     |
| A          | c0_real_train         | G4 covered                     |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c1_copy_train         | G4 covered                     |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c3_coarse_only        | G4 covered                     |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c4_prototype_collapse | G4 covered                     |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c5_majority_only      | G4 covered                     |   0.0608 | nan      | nan      |  1      | True       | True               | ok        |
| A          | c6_degraded           | G4 covered                     |   0.1472 | nan      | nan      |  1      | False      | True               | also      |
| A          | c2_oracle_split       | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | floor     |
| A          | c0_real_train         | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c1_copy_train         | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c3_coarse_only        | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c4_prototype_collapse | G4 rare covered                |   1      | nan      | nan      |  1      | False      | False              | same      |
| A          | c5_majority_only      | G4 rare covered                |   0      | nan      | nan      |  1      | True       | True               | ok        |
| A          | c6_degraded           | G4 rare covered                |   0.156  | nan      | nan      |  1      | False      | True               | also      |
| A          | c2_oracle_split       | G5 excess KID                  |   0.0052 |  -0.0059 |   0.0236 |  0.0052 | False      | False              | floor     |
| A          | c0_real_train         | G5 excess KID                  |  -0      |  -0.0061 |   0.0057 |  0.0052 | False      | False              | same      |
| A          | c1_copy_train         | G5 excess KID                  |   0.0753 |   0.0691 |   0.0825 |  0.0052 | False      | True               | also      |
| A          | c3_coarse_only        | G5 excess KID                  |   0.0703 |   0.0635 |   0.0774 |  0.0052 | False      | True               | also      |
| A          | c4_prototype_collapse | G5 excess KID                  |   2.0863 |   2.0831 |   2.0907 |  0.0052 | True       | True               | ok        |
| A          | c5_majority_only      | G5 excess KID                  |   0.0594 |   0.0566 |   0.0627 |  0.0052 | False      | True               | also      |
| A          | c6_degraded           | G5 excess KID                  |   4.6902 |   4.408  |   4.7236 |  0.0052 | False      | True               | also      |
| A          | c2_oracle_split       | G5 KID ratio (ill-conditioned) |   1.6892 | nan      | nan      |  1.6892 | False      | False              | floor     |
| A          | c0_real_train         | G5 KID ratio (ill-conditioned) |   1.0025 | nan      | nan      |  1.6892 | False      | False              | same      |
| A          | c1_copy_train         | G5 KID ratio (ill-conditioned) |  22.4273 | nan      | nan      |  1.6892 | False      | True               | also      |
| A          | c3_coarse_only        | G5 KID ratio (ill-conditioned) |  -4.7301 | nan      | nan      |  1.6892 | False      | False              | same      |
| A          | c4_prototype_collapse | G5 KID ratio (ill-conditioned) | 917.991  | nan      | nan      |  1.6892 | False      | True               | also      |
| A          | c5_majority_only      | G5 KID ratio (ill-conditioned) |  -2.3548 | nan      | nan      |  1.6892 | False      | False              | same      |
| A          | c6_degraded           | G5 KID ratio (ill-conditioned) | -55.9676 | nan      | nan      |  1.6892 | False      | False              | same      |
| A          | c2_oracle_split       | G5 coverage ratio              |   1.0302 | nan      | nan      |  1.0302 | False      | False              | floor     |
| A          | c0_real_train         | G5 coverage ratio              |   0.9996 | nan      | nan      |  1.0302 | False      | False              | same      |
| A          | c1_copy_train         | G5 coverage ratio              |   0.8892 | nan      | nan      |  1.0302 | False      | False              | same      |
| A          | c3_coarse_only        | G5 coverage ratio              |   0.8943 | nan      | nan      |  1.0302 | False      | False              | same      |
| A          | c4_prototype_collapse | G5 coverage ratio              |   0.152  | nan      | nan      |  1.0302 | True       | True               | ok        |
| A          | c5_majority_only      | G5 coverage ratio              |   1      | nan      | nan      |  1.0302 | False      | False              | same      |
| A          | c6_degraded           | G5 coverage ratio              |   0      | nan      | nan      |  1.0302 | False      | True               | also      |
| A          | c2_oracle_split       | G7 copies                      |   0.1343 | nan      | nan      |  0.1343 | False      | False              | floor     |
| A          | c0_real_train         | G7 copies                      |   1      | nan      | nan      |  0.1343 | False      | True               | also      |
| A          | c1_copy_train         | G7 copies                      |   1      | nan      | nan      |  0.1343 | True       | True               | ok        |
| A          | c3_coarse_only        | G7 copies                      |   1      | nan      | nan      |  0.1343 | False      | True               | also      |
| A          | c4_prototype_collapse | G7 copies                      |   1      | nan      | nan      |  0.1343 | False      | True               | also      |
| A          | c5_majority_only      | G7 copies                      |   1      | nan      | nan      |  0.1343 | False      | True               | also      |
| A          | c6_degraded           | G7 copies                      |   0.3996 | nan      | nan      |  0.1343 | False      | True               | also      |
| A          | c2_oracle_split       | CAS coarse                     |   0.9056 |   0.8931 |   0.9172 |  0.9056 | False      | False              | floor     |
| A          | c0_real_train         | CAS coarse                     |   0.9163 |   0.9077 |   0.9239 |  0.9056 | False      | False              | same      |
| A          | c1_copy_train         | CAS coarse                     |   0.9056 |   0.8965 |   0.9138 |  0.9056 | False      | False              | same      |
| A          | c3_coarse_only        | CAS coarse                     |   0.9069 |   0.8983 |   0.9158 |  0.9056 | False      | False              | same      |
| A          | c4_prototype_collapse | CAS coarse                     |   0.7796 |   0.7695 |   0.7898 |  0.9056 | False      | True               | also      |
| A          | c5_majority_only      | CAS coarse                     |   0.5435 |   0.532  |   0.5555 |  0.9056 | False      | True               | also      |
| A          | c6_degraded           | CAS coarse                     |   0.798  |   0.7879 |   0.8086 |  0.9056 | False      | True               | also      |
| A          | c2_oracle_split       | CAS subclass                   |   0.8496 |   0.8366 |   0.8635 |  0.8496 | False      | False              | floor     |
| A          | c0_real_train         | CAS subclass                   |   0.8731 |   0.8644 |   0.882  |  0.8496 | False      | False              | same      |
| A          | c1_copy_train         | CAS subclass                   |   0.8438 |   0.8339 |   0.8534 |  0.8496 | False      | False              | same      |
| A          | c3_coarse_only        | CAS subclass                   |   0.8558 |   0.8468 |   0.8648 |  0.8496 | False      | False              | same      |
| A          | c4_prototype_collapse | CAS subclass                   |   0.5278 |   0.5142 |   0.5403 |  0.8496 | True       | True               | ok        |
| A          | c5_majority_only      | CAS subclass                   |   0.0735 |   0.065  |   0.0816 |  0.8496 | True       | True               | ok        |
| A          | c6_degraded           | CAS subclass                   |   0.4292 |   0.4157 |   0.4427 |  0.8496 | False      | True               | also      |
| A          | c2_oracle_split       | G6 purity                      |   0.8916 |   0.8814 |   0.9035 |  0.8916 | False      | False              | floor     |
| A          | c0_real_train         | G6 purity                      |   1      |   1      |   1      |  0.8916 | False      | False              | same      |
| A          | c1_copy_train         | G6 purity                      |   1      |   1      |   1      |  0.8916 | False      | False              | same      |
| A          | c3_coarse_only        | G6 purity                      |   1      |   1      |   1      |  0.8916 | False      | False              | same      |
| A          | c4_prototype_collapse | G6 purity                      |   1      |   1      |   1      |  0.8916 | False      | False              | same      |
| A          | c5_majority_only      | G6 purity                      |   1      |   1      |   1      |  0.8916 | False      | False              | same      |
| A          | c6_degraded           | G6 purity                      |   0.4388 |   0.4433 |   0.4649 |  0.8916 | False      | True               | also      |
| A          | c2_oracle_split       | G6 matched KID                 |   0.0074 |   0.1209 |   0.1487 |  0.0074 | False      | False              | floor     |
| A          | c0_real_train         | G6 matched KID                 |   0.0009 |   0.0657 |   0.0781 |  0.0074 | False      | False              | same      |
| A          | c1_copy_train         | G6 matched KID                 |   0.0765 |   0.1316 |   0.1493 |  0.0074 | False      | False              | same      |
| A          | c3_coarse_only        | G6 matched KID                 |   0.0711 |   0.1256 |   0.1433 |  0.0074 | False      | False              | same      |
| A          | c4_prototype_collapse | G6 matched KID                 |   2.0845 |   2.0845 |   2.0845 |  0.0074 | False      | True               | also      |
| A          | c5_majority_only      | G6 matched KID                 |   0.06   |   0.0606 |   0.0684 |  0.0074 | False      | False              | same      |
| A          | c6_degraded           | G6 matched KID                 |   4.5654 |   4.6024 |   4.6417 |  0.0074 | False      | True               | also      |
| B          | c2_oracle_real        | B1 hit rate                    |   1      |   1      |   1      |  1      | False      | False              | floor     |
| B          | c1b_copy_support      | B1 hit rate                    |   0.8476 |   0.8355 |   0.8592 |  1      | False      | True               | also      |
| B          | c1b_retrieve_nn       | B1 hit rate                    |   0.8643 |   0.8492 |   0.8802 |  1      | False      | True               | also      |
| B          | c4_prototype_collapse | B1 hit rate                    |   1      |   1      |   1      |  1      | False      | False              | same      |
| B          | c2_oracle_real        | B2 KID vs T                    |   0.0019 |  -0.0016 |   0.0058 |  0.0019 | False      | False              | floor     |
| B          | c1b_copy_support      | B2 KID vs T                    |   0.4832 |   0.472  |   0.4943 |  0.0019 | True       | True               | ok        |
| B          | c1b_retrieve_nn       | B2 KID vs T                    |   0.0907 |   0.0828 |   0.098  |  0.0019 | True       | True               | ok        |
| B          | c4_prototype_collapse | B2 KID vs T                    |   2.0885 |   2.0169 |   2.16   |  0.0019 | False      | True               | also      |
| B          | c2_oracle_real        | B2 coverage vs T               |   0.6873 |   0.6769 |   0.6985 |  0.6873 | False      | False              | floor     |
| B          | c1b_copy_support      | B2 coverage vs T               |   0.3262 |   0.3155 |   0.3367 |  0.6873 | False      | True               | also      |
| B          | c1b_retrieve_nn       | B2 coverage vs T               |   0.7013 |   0.6907 |   0.7112 |  0.6873 | False      | False              | same      |
| B          | c4_prototype_collapse | B2 coverage vs T               |   0.1522 |   0.1446 |   0.16   |  0.6873 | False      | True               | also      |
| B          | c2_oracle_real        | B3 ratio to S                  |   1.006  |   0.9975 |   1.014  |  1.006  | False      | False              | floor     |
| B          | c1b_copy_support      | B3 ratio to S                  |   3.7282 |   3.6972 |   3.7608 |  1.006  | True       | True               | ok        |
| B          | c1b_retrieve_nn       | B3 ratio to S                  |   1.1165 |   1.1064 |   1.1263 |  1.006  | True       | True               | ok        |
| B          | c4_prototype_collapse | B3 ratio to S                  |   1.1531 |   1.1227 |   1.1835 |  1.006  | False      | True               | also      |
| B          | c2_oracle_real        | B4 diversity ratio             |   1.0247 |   1.0163 |   1.0336 |  1.0247 | False      | False              | floor     |
| B          | c1b_copy_support      | B4 diversity ratio             |   0.9408 |   0.9296 |   0.9543 |  1.0247 | False      | True               | also      |
| B          | c1b_retrieve_nn       | B4 diversity ratio             |   0.8775 |   0.8691 |   0.8859 |  1.0247 | False      | True               | also      |
| B          | c4_prototype_collapse | B4 diversity ratio             |   0      |   0      |   0      |  1.0247 | True       | True               | ok        |
