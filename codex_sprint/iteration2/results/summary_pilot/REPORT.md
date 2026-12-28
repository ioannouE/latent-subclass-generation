# Iteration 2 · pilot

Each row averages coarse classes equally, then three seeds. Values are fractions. AP ranks the training gallery within each query's coarse class. The same training-derived counts apply across representations. Exclusions follow the repository split loader.

| dataset     | method        |    acc |     ap |   coverage |    ari |   coarse |   recall1 |    d01 |    d12 |   pr_subclass |   k_error |
|:------------|:--------------|-------:|-------:|-----------:|-------:|---------:|----------:|-------:|-------:|--------------:|----------:|
| cifar100    | conditional   | 0.9195 | 0.8834 |     0.9767 | 0.8341 |   0.9703 |    0.9401 | 0.5961 | 0.8911 |       22.8365 |    0.0000 |
| cifar100    | dino          | 0.9070 | 0.7653 |     0.9600 | 0.8088 |   0.9642 |    0.9204 | 0.7336 | 0.9210 |       21.7934 |    0.0000 |
| cifar100    | pooled        | 0.9154 | 0.8520 |     0.9767 | 0.8253 |   0.9628 |    0.9285 | 0.6870 | 1.0156 |       24.1550 |    0.0000 |
| cifar100    | pooled_concat | 0.9186 | 0.8620 |     0.9767 | 0.8325 |   0.9674 |    0.9358 | 0.7081 | 0.9701 |       24.7056 |    0.0000 |
| cifar100    | pooled_joint  | 0.9190 | 0.8790 |     0.9767 | 0.8329 |   0.9710 |    0.9383 | 0.6097 | 0.8312 |       22.6530 |    0.0000 |
| cifar100    | shuffled      | 0.9173 | 0.8386 |     0.9767 | 0.8295 |   0.9710 |    0.9317 | 0.7214 | 0.6774 |       23.6492 |    0.0000 |
| maskcon_new | conditional   | 0.8511 | 0.8492 |     0.9033 | 0.7645 |   0.9655 |    0.8624 | 0.3959 | 0.8247 |        2.5298 |    0.4167 |
| maskcon_new | dino          | 0.8139 | 0.8001 |     0.8622 | 0.7239 |   0.9538 |    0.8459 | 0.4089 | 0.8798 |        2.4962 |    0.4167 |
| maskcon_new | pooled        | 0.8362 | 0.8241 |     0.9010 | 0.7311 |   0.9643 |    0.8465 | 0.4491 | 0.9345 |        2.6136 |    0.4167 |
| maskcon_new | pooled_concat | 0.8363 | 0.8404 |     0.8868 | 0.7507 |   0.9628 |    0.8605 | 0.4306 | 0.9083 |        2.5755 |    0.4167 |
| maskcon_new | pooled_joint  | 0.8488 | 0.8499 |     0.9019 | 0.7620 |   0.9655 |    0.8620 | 0.3832 | 0.7988 |        2.5178 |    0.4167 |
| maskcon_new | shuffled      | 0.8433 | 0.8358 |     0.8844 | 0.7554 |   0.9700 |    0.8580 | 0.4448 | 0.6955 |        2.5583 |    0.4167 |

## Paired differences

Method minus baseline after averaging seeds. Bounds resample coarse classes with replacement 10,000 times and do not adjust for multiple comparisons.

| dataset     | method       | baseline      | metric   |   delta |     low |    high |   positive |   parents |
|:------------|:-------------|:--------------|:---------|--------:|--------:|--------:|-----------:|----------:|
| cifar100    | pooled_joint | pooled_concat | acc      |  0.0004 | -0.0005 |  0.0015 |          7 |        20 |
| cifar100    | pooled_joint | pooled_concat | ap       |  0.0170 |  0.0143 |  0.0199 |         20 |        20 |
| cifar100    | conditional  | pooled_joint  | acc      |  0.0005 | -0.0003 |  0.0013 |          8 |        20 |
| cifar100    | conditional  | pooled_joint  | ap       |  0.0044 |  0.0034 |  0.0055 |         20 |        20 |
| cifar100    | pooled_joint | shuffled      | acc      |  0.0017 |  0.0004 |  0.0031 |         14 |        20 |
| cifar100    | pooled_joint | shuffled      | ap       |  0.0404 |  0.0348 |  0.0463 |         20 |        20 |
| maskcon_new | pooled_joint | pooled_concat | acc      |  0.0125 | -0.0019 |  0.0266 |          5 |         8 |
| maskcon_new | pooled_joint | pooled_concat | ap       |  0.0095 |  0.0065 |  0.0134 |          8 |         8 |
| maskcon_new | conditional  | pooled_joint  | acc      |  0.0023 | -0.0055 |  0.0097 |          4 |         8 |
| maskcon_new | conditional  | pooled_joint  | ap       | -0.0007 | -0.0011 | -0.0004 |          0 |         8 |
| maskcon_new | pooled_joint | shuffled      | acc      |  0.0054 | -0.0059 |  0.0154 |          5 |         8 |
| maskcon_new | pooled_joint | shuffled      | ap       |  0.0141 |  0.0106 |  0.0193 |          8 |         8 |

## Fraction of seeds using fallback counts

| dataset     |   0 |   1 |   2 |
|:------------|----:|----:|----:|
| cifar100    |   0 |   0 |   0 |
| maskcon_new |   0 |   0 |   0 |
