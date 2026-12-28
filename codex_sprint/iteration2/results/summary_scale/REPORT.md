# Iteration 2 · scale

Each row averages coarse classes equally, then three seeds. Values are fractions. AP ranks the training gallery within each query's coarse class. The same training-derived counts apply across representations. Exclusions follow the repository split loader.

| dataset     | method    |    acc |     ap |   coverage |    ari |   coarse |   recall1 |    d01 |    d12 |   pr_subclass |   k_error |
|:------------|:----------|-------:|-------:|-----------:|-------:|---------:|----------:|-------:|-------:|--------------:|----------:|
| cifar100    | double    | 0.8836 | 0.8025 |     0.9500 | 0.7866 |   0.9679 |    0.9235 | 0.5995 | 0.7195 |       19.4462 |    0.0000 |
| cifar100    | estimated | 0.9088 | 0.8453 |     0.9600 | 0.8223 |   0.9689 |    0.9302 | 0.5845 | 0.7649 |       19.0683 |    0.0000 |
| cifar100    | half      | 0.9108 | 0.8292 |     0.9633 | 0.8244 |   0.9681 |    0.9309 | 0.6151 | 0.7731 |       17.4550 |    0.0000 |
| cifar100    | permuted  | 0.8672 | 0.7205 |     0.9400 | 0.7538 |   0.9656 |    0.9120 | 0.7504 | 0.5541 |       19.8129 |    0.0000 |
| maskcon_new | double    | 0.8049 | 0.8089 |     0.8649 | 0.7249 |   0.9608 |    0.8485 | 0.3336 | 0.7653 |        2.4262 |    0.4167 |
| maskcon_new | estimated | 0.8186 | 0.8225 |     0.8642 | 0.7301 |   0.9608 |    0.8558 | 0.3475 | 0.7797 |        2.4152 |    0.4167 |
| maskcon_new | half      | 0.8124 | 0.8151 |     0.8637 | 0.7239 |   0.9605 |    0.8489 | 0.3695 | 0.7828 |        2.3870 |    0.4167 |
| maskcon_new | permuted  | 0.8059 | 0.7917 |     0.8624 | 0.7156 |   0.9600 |    0.8444 | 0.4234 | 0.6273 |        2.4769 |    0.4167 |

## Paired differences

Method minus baseline after averaging seeds. Bounds resample coarse classes with replacement 10,000 times and do not adjust for multiple comparisons.

| dataset     | method    | baseline   | metric   |   delta |     low |   high |   positive |   parents |
|:------------|:----------|:-----------|:---------|--------:|--------:|-------:|-----------:|----------:|
| cifar100    | estimated | half       | acc      | -0.0021 | -0.0073 | 0.0017 |          8 |        20 |
| cifar100    | estimated | half       | ap       |  0.0161 |  0.0114 | 0.0218 |         20 |        20 |
| cifar100    | estimated | double     | acc      |  0.0252 |  0.0092 | 0.0477 |         18 |        20 |
| cifar100    | estimated | double     | ap       |  0.0427 |  0.0330 | 0.0530 |         20 |        20 |
| cifar100    | estimated | permuted   | acc      |  0.0416 |  0.0211 | 0.0681 |         19 |        20 |
| cifar100    | estimated | permuted   | ap       |  0.1248 |  0.1076 | 0.1431 |         20 |        20 |
| maskcon_new | estimated | half       | acc      |  0.0063 | -0.0054 | 0.0182 |          5 |         8 |
| maskcon_new | estimated | half       | ap       |  0.0074 |  0.0034 | 0.0130 |          8 |         8 |
| maskcon_new | estimated | double     | acc      |  0.0137 | -0.0035 | 0.0364 |          6 |         8 |
| maskcon_new | estimated | double     | ap       |  0.0137 |  0.0109 | 0.0169 |          8 |         8 |
| maskcon_new | estimated | permuted   | acc      |  0.0128 | -0.0002 | 0.0282 |          4 |         8 |
| maskcon_new | estimated | permuted   | ap       |  0.0308 |  0.0252 | 0.0369 |          8 |         8 |

## Fraction of seeds using fallback counts

| dataset     |   0 |   1 |   2 |
|:------------|----:|----:|----:|
| cifar100    |   0 |   0 |   0 |
| maskcon_new |   0 |   0 |   0 |
