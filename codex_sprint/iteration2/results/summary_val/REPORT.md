# Iteration 2 · val

Each row averages coarse classes equally, then three seeds. Values are fractions. AP ranks the training gallery within each query's coarse class. The same training-derived counts apply across representations. Exclusions follow the repository split loader.

| dataset     | method        |    acc |     ap |   coverage |    ari |   coarse |   recall1 |    d01 |    d12 |   pr_subclass |   k_error |
|:------------|:--------------|-------:|-------:|-----------:|-------:|---------:|----------:|-------:|-------:|--------------:|----------:|
| cifar100    | conditional   | 0.9122 | 0.8796 |     0.9833 | 0.8200 |   0.9708 |    0.9393 | 0.5978 | 0.8914 |       22.8087 |    0.0000 |
| cifar100    | dino          | 0.9070 | 0.7653 |     0.9600 | 0.8088 |   0.9642 |    0.9204 | 0.7336 | 0.9210 |       21.7934 |    0.0000 |
| cifar100    | pooled        | 0.9154 | 0.8520 |     0.9767 | 0.8253 |   0.9628 |    0.9285 | 0.6870 | 1.0156 |       24.1550 |    0.0000 |
| cifar100    | pooled_concat | 0.9186 | 0.8620 |     0.9767 | 0.8325 |   0.9674 |    0.9358 | 0.7081 | 0.9701 |       24.7056 |    0.0000 |
| cifar100    | pooled_joint  | 0.9190 | 0.8790 |     0.9767 | 0.8329 |   0.9710 |    0.9383 | 0.6097 | 0.8312 |       22.6530 |    0.0000 |
| cifar100    | shuffled      | 0.9101 | 0.8347 |     0.9833 | 0.8144 |   0.9701 |    0.9319 | 0.7228 | 0.6779 |       23.7145 |    0.0000 |
| cifar100    | ward          | 0.9073 | 0.8450 |     0.9833 | 0.8110 |   0.9642 |    0.9245 | 0.6897 | 1.0169 |       24.2955 |    0.0000 |
| cifar100    | ward_concat   | 0.9114 | 0.8576 |     0.9833 | 0.8182 |   0.9686 |    0.9355 | 0.7095 | 0.9708 |       24.8016 |    0.0000 |
| cifar100    | ward_joint    | 0.9113 | 0.8750 |     0.9833 | 0.8182 |   0.9706 |    0.9367 | 0.6114 | 0.8316 |       22.6365 |    0.0000 |
| maskcon_new | conditional   | 0.8461 | 0.8468 |     0.8965 | 0.7613 |   0.9645 |    0.8616 | 0.3977 | 0.8241 |        2.5209 |    0.4167 |
| maskcon_new | dino          | 0.8139 | 0.8001 |     0.8622 | 0.7239 |   0.9538 |    0.8459 | 0.4089 | 0.8798 |        2.4962 |    0.4167 |
| maskcon_new | pooled        | 0.8362 | 0.8241 |     0.9010 | 0.7311 |   0.9643 |    0.8465 | 0.4491 | 0.9345 |        2.6136 |    0.4167 |
| maskcon_new | pooled_concat | 0.8363 | 0.8404 |     0.8868 | 0.7507 |   0.9628 |    0.8605 | 0.4306 | 0.9083 |        2.5755 |    0.4167 |
| maskcon_new | pooled_joint  | 0.8488 | 0.8499 |     0.9019 | 0.7620 |   0.9655 |    0.8620 | 0.3832 | 0.7988 |        2.5178 |    0.4167 |
| maskcon_new | shuffled      | 0.8363 | 0.8341 |     0.8825 | 0.7486 |   0.9681 |    0.8602 | 0.4460 | 0.6943 |        2.5510 |    0.4167 |
| maskcon_new | ward          | 0.8390 | 0.8200 |     0.9126 | 0.7397 |   0.9603 |    0.8427 | 0.4524 | 0.9328 |        2.5923 |    0.4167 |
| maskcon_new | ward_concat   | 0.8448 | 0.8382 |     0.8889 | 0.7654 |   0.9615 |    0.8572 | 0.4323 | 0.9074 |        2.5646 |    0.4167 |
| maskcon_new | ward_joint    | 0.8465 | 0.8475 |     0.8948 | 0.7645 |   0.9652 |    0.8640 | 0.3849 | 0.7981 |        2.5088 |    0.4167 |

## Paired differences

Method minus baseline after averaging seeds. Bounds resample coarse classes with replacement 10,000 times and do not adjust for multiple comparisons.

| dataset     | method       | baseline      | metric   |   delta |     low |    high |   positive |   parents |
|:------------|:-------------|:--------------|:---------|--------:|--------:|--------:|-----------:|----------:|
| cifar100    | pooled_joint | pooled_concat | acc      |  0.0004 | -0.0005 |  0.0015 |          7 |        20 |
| cifar100    | pooled_joint | pooled_concat | ap       |  0.0170 |  0.0143 |  0.0199 |         20 |        20 |
| cifar100    | ward         | pooled        | acc      | -0.0081 | -0.0159 | -0.0008 |          7 |        20 |
| cifar100    | ward         | pooled        | ap       | -0.0070 | -0.0145 | -0.0001 |          9 |        20 |
| cifar100    | ward_concat  | pooled_concat | acc      | -0.0072 | -0.0138 | -0.0013 |          6 |        20 |
| cifar100    | ward_concat  | pooled_concat | ap       | -0.0044 | -0.0095 |  0.0005 |          8 |        20 |
| cifar100    | ward_joint   | pooled_joint  | acc      | -0.0077 | -0.0137 | -0.0019 |          5 |        20 |
| cifar100    | ward_joint   | pooled_joint  | ap       | -0.0040 | -0.0090 |  0.0008 |          8 |        20 |
| cifar100    | ward_joint   | ward_concat   | acc      | -0.0001 | -0.0019 |  0.0015 |          8 |        20 |
| cifar100    | ward_joint   | ward_concat   | ap       |  0.0174 |  0.0146 |  0.0204 |         20 |        20 |
| cifar100    | ward_joint   | dino          | acc      |  0.0043 | -0.0109 |  0.0205 |          9 |        20 |
| cifar100    | ward_joint   | dino          | ap       |  0.1097 |  0.0889 |  0.1313 |         20 |        20 |
| cifar100    | conditional  | ward_joint    | acc      |  0.0009 | -0.0002 |  0.0020 |          8 |        20 |
| cifar100    | conditional  | ward_joint    | ap       |  0.0046 |  0.0035 |  0.0057 |         20 |        20 |
| cifar100    | ward_joint   | shuffled      | acc      |  0.0012 | -0.0034 |  0.0059 |         10 |        20 |
| cifar100    | ward_joint   | shuffled      | ap       |  0.0403 |  0.0349 |  0.0457 |         20 |        20 |
| maskcon_new | pooled_joint | pooled_concat | acc      |  0.0125 | -0.0017 |  0.0264 |          5 |         8 |
| maskcon_new | pooled_joint | pooled_concat | ap       |  0.0095 |  0.0065 |  0.0133 |          8 |         8 |
| maskcon_new | ward         | pooled        | acc      |  0.0028 | -0.0058 |  0.0123 |          4 |         8 |
| maskcon_new | ward         | pooled        | ap       | -0.0041 | -0.0118 |  0.0030 |          3 |         8 |
| maskcon_new | ward_concat  | pooled_concat | acc      |  0.0086 | -0.0059 |  0.0235 |          4 |         8 |
| maskcon_new | ward_concat  | pooled_concat | ap       | -0.0022 | -0.0080 |  0.0030 |          3 |         8 |
| maskcon_new | ward_joint   | pooled_joint  | acc      | -0.0023 | -0.0171 |  0.0099 |          3 |         8 |
| maskcon_new | ward_joint   | pooled_joint  | ap       | -0.0024 | -0.0085 |  0.0030 |          4 |         8 |
| maskcon_new | ward_joint   | ward_concat   | acc      |  0.0016 | -0.0056 |  0.0107 |          3 |         8 |
| maskcon_new | ward_joint   | ward_concat   | ap       |  0.0093 |  0.0071 |  0.0116 |          8 |         8 |
| maskcon_new | ward_joint   | dino          | acc      |  0.0326 |  0.0175 |  0.0487 |          7 |         8 |
| maskcon_new | ward_joint   | dino          | ap       |  0.0474 |  0.0328 |  0.0616 |          8 |         8 |
| maskcon_new | conditional  | ward_joint    | acc      | -0.0003 | -0.0116 |  0.0094 |          4 |         8 |
| maskcon_new | conditional  | ward_joint    | ap       | -0.0007 | -0.0011 | -0.0004 |          0 |         8 |
| maskcon_new | ward_joint   | shuffled      | acc      |  0.0102 |  0.0007 |  0.0198 |          5 |         8 |
| maskcon_new | ward_joint   | shuffled      | ap       |  0.0134 |  0.0104 |  0.0166 |          8 |         8 |

## Fraction of seeds using fallback counts

| dataset     |   0 |   1 |   2 |
|:------------|----:|----:|----:|
| cifar100    |   0 |   0 |   0 |
| maskcon_new |   0 |   0 |   0 |
