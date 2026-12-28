# Iteration 2 · test

Each row averages coarse classes equally, then three seeds. Values are fractions. AP ranks the training gallery within each query's coarse class. The same training-derived counts apply across representations. Exclusions follow the repository split loader.

| dataset         | method        |    acc |     ap |   coverage |    ari |   coarse |   recall1 |    d01 |    d12 |   pr_subclass |   k_error |
|:----------------|:--------------|-------:|-------:|-----------:|-------:|---------:|----------:|-------:|-------:|--------------:|----------:|
| breeds_entity30 | conditional   | 0.9016 | 0.8778 |     0.9778 | 0.8319 |   0.9705 |    0.9324 | 0.5620 | 0.8791 |       24.7097 |    0.4444 |
| breeds_entity30 | dino          | 0.8889 | 0.8080 |     0.9681 | 0.8212 |   0.9640 |    0.9239 | 0.6471 | 0.9500 |       19.7247 |    0.4444 |
| breeds_entity30 | pooled        | 0.8840 | 0.8442 |     0.9750 | 0.8086 |   0.9655 |    0.9149 | 0.6201 | 0.9896 |       31.9531 |    0.4444 |
| breeds_entity30 | pooled_concat | 0.8941 | 0.8699 |     0.9764 | 0.8226 |   0.9690 |    0.9302 | 0.6331 | 0.9699 |       27.2214 |    0.4444 |
| breeds_entity30 | pooled_joint  | 0.8946 | 0.8755 |     0.9722 | 0.8248 |   0.9710 |    0.9316 | 0.5571 | 0.8416 |       24.6196 |    0.4444 |
| breeds_entity30 | shuffled      | 0.8934 | 0.8525 |     0.9750 | 0.8201 |   0.9702 |    0.9284 | 0.6470 | 0.6876 |       25.8409 |    0.4444 |
| breeds_entity30 | ward          | 0.8897 | 0.8475 |     0.9778 | 0.8126 |   0.9666 |    0.9169 | 0.6193 | 0.9893 |       31.9464 |    0.4444 |
| breeds_entity30 | ward_concat   | 0.8973 | 0.8717 |     0.9778 | 0.8257 |   0.9692 |    0.9307 | 0.6327 | 0.9697 |       27.2042 |    0.4444 |
| breeds_entity30 | ward_joint    | 0.8995 | 0.8773 |     0.9792 | 0.8291 |   0.9710 |    0.9321 | 0.5565 | 0.8414 |       24.6035 |    0.4444 |
| breeds_living17 | conditional   | 0.8872 | 0.8455 |     0.9706 | 0.7508 |   0.9914 |    0.8995 | 0.5468 | 0.8457 |       18.1777 |    0.0000 |
| breeds_living17 | dino          | 0.8619 | 0.7843 |     0.9412 | 0.7235 |   0.9921 |    0.8956 | 0.6739 | 0.8551 |       19.0983 |    0.0000 |
| breeds_living17 | pooled        | 0.8764 | 0.8077 |     0.9853 | 0.7268 |   0.9890 |    0.8844 | 0.6731 | 0.9526 |       19.2473 |    0.0000 |
| breeds_living17 | pooled_concat | 0.8820 | 0.8273 |     0.9804 | 0.7397 |   0.9900 |    0.8975 | 0.6727 | 0.9046 |       20.9868 |    0.0000 |
| breeds_living17 | pooled_joint  | 0.8827 | 0.8407 |     0.9804 | 0.7410 |   0.9921 |    0.8997 | 0.5727 | 0.7576 |       18.4710 |    0.0000 |
| breeds_living17 | shuffled      | 0.8844 | 0.8244 |     0.9706 | 0.7445 |   0.9921 |    0.8970 | 0.6790 | 0.5909 |       20.9602 |    0.0000 |
| breeds_living17 | ward          | 0.8801 | 0.8102 |     0.9755 | 0.7347 |   0.9889 |    0.8876 | 0.6724 | 0.9536 |       19.3304 |    0.0000 |
| breeds_living17 | ward_concat   | 0.8855 | 0.8286 |     0.9706 | 0.7465 |   0.9901 |    0.8973 | 0.6723 | 0.9051 |       21.0538 |    0.0000 |
| breeds_living17 | ward_joint    | 0.8860 | 0.8421 |     0.9706 | 0.7480 |   0.9915 |    0.8992 | 0.5720 | 0.7581 |       18.5836 |    0.0000 |
| cifar100        | conditional   | 0.9078 | 0.8782 |     0.9700 | 0.8138 |   0.9709 |    0.9361 | 0.5991 | 0.8913 |       30.8516 |    0.0000 |
| cifar100        | dino          | 0.9019 | 0.7664 |     0.9600 | 0.8021 |   0.9636 |    0.9233 | 0.7334 | 0.9207 |       28.8581 |    0.0000 |
| cifar100        | pooled        | 0.9093 | 0.8496 |     0.9633 | 0.8148 |   0.9648 |    0.9295 | 0.6898 | 1.0162 |       32.7675 |    0.0000 |
| cifar100        | pooled_concat | 0.9124 | 0.8607 |     0.9667 | 0.8213 |   0.9680 |    0.9343 | 0.7095 | 0.9702 |       33.6680 |    0.0000 |
| cifar100        | pooled_joint  | 0.9131 | 0.8777 |     0.9633 | 0.8228 |   0.9709 |    0.9358 | 0.6112 | 0.8309 |       30.3658 |    0.0000 |
| cifar100        | shuffled      | 0.9048 | 0.8343 |     0.9667 | 0.8063 |   0.9699 |    0.9325 | 0.7239 | 0.6774 |       32.3031 |    0.0000 |
| cifar100        | ward          | 0.9024 | 0.8429 |     0.9700 | 0.8029 |   0.9651 |    0.9301 | 0.6920 | 1.0174 |       33.2872 |    0.0000 |
| cifar100        | ward_concat   | 0.9075 | 0.8565 |     0.9700 | 0.8123 |   0.9685 |    0.9336 | 0.7107 | 0.9708 |       34.0114 |    0.0000 |
| cifar100        | ward_joint    | 0.9069 | 0.8738 |     0.9767 | 0.8113 |   0.9710 |    0.9356 | 0.6127 | 0.8311 |       30.4801 |    0.0000 |
| maskcon_new     | conditional   | 0.8309 | 0.8474 |     0.8699 | 0.7884 |   0.9789 |    0.9323 | 0.3973 | 0.8214 |        9.7651 |    0.4167 |
| maskcon_new     | dino          | 0.7895 | 0.7963 |     0.8231 | 0.7484 |   0.9436 |    0.9355 | 0.4146 | 0.8766 |        9.0461 |    0.4167 |
| maskcon_new     | pooled        | 0.8242 | 0.8320 |     0.8690 | 0.7680 |   0.9714 |    0.9310 | 0.4443 | 0.9329 |       11.7365 |    0.4167 |
| maskcon_new     | pooled_concat | 0.8199 | 0.8420 |     0.8478 | 0.7817 |   0.9690 |    0.9328 | 0.4309 | 0.9059 |       10.5858 |    0.4167 |
| maskcon_new     | pooled_joint  | 0.8329 | 0.8520 |     0.8766 | 0.7894 |   0.9798 |    0.9334 | 0.3832 | 0.7954 |        9.7272 |    0.4167 |
| maskcon_new     | shuffled      | 0.8216 | 0.8339 |     0.8622 | 0.7767 |   0.9820 |    0.9318 | 0.4457 | 0.6901 |       10.3060 |    0.4167 |
| maskcon_new     | ward          | 0.8193 | 0.8258 |     0.8692 | 0.7607 |   0.9737 |    0.9290 | 0.4469 | 0.9315 |       11.3850 |    0.4167 |
| maskcon_new     | ward_concat   | 0.8263 | 0.8386 |     0.8643 | 0.7850 |   0.9700 |    0.9325 | 0.4322 | 0.9052 |       10.4081 |    0.4167 |
| maskcon_new     | ward_joint    | 0.8316 | 0.8482 |     0.8743 | 0.7887 |   0.9805 |    0.9322 | 0.3844 | 0.7949 |        9.5687 |    0.4167 |

## Paired differences

Method minus baseline after averaging seeds. Bounds resample coarse classes with replacement 10,000 times and do not adjust for multiple comparisons.

| dataset         | method       | baseline      | metric   |   delta |     low |    high |   positive |   parents |
|:----------------|:-------------|:--------------|:---------|--------:|--------:|--------:|-----------:|----------:|
| breeds_entity30 | pooled_joint | pooled_concat | acc      |  0.0005 | -0.0022 |  0.0035 |         13 |        30 |
| breeds_entity30 | pooled_joint | pooled_concat | ap       |  0.0057 |  0.0046 |  0.0068 |         29 |        30 |
| breeds_entity30 | ward         | pooled        | acc      |  0.0057 | -0.0006 |  0.0128 |         18 |        30 |
| breeds_entity30 | ward         | pooled        | ap       |  0.0033 | -0.0013 |  0.0082 |         18 |        30 |
| breeds_entity30 | ward_concat  | pooled_concat | acc      |  0.0032 | -0.0005 |  0.0073 |         15 |        30 |
| breeds_entity30 | ward_concat  | pooled_concat | ap       |  0.0018 | -0.0008 |  0.0045 |         19 |        30 |
| breeds_entity30 | ward_joint   | pooled_joint  | acc      |  0.0049 |  0.0005 |  0.0098 |         19 |        30 |
| breeds_entity30 | ward_joint   | pooled_joint  | ap       |  0.0018 | -0.0004 |  0.0042 |         18 |        30 |
| breeds_entity30 | ward_joint   | ward_concat   | acc      |  0.0022 | -0.0006 |  0.0053 |         17 |        30 |
| breeds_entity30 | ward_joint   | ward_concat   | ap       |  0.0057 |  0.0046 |  0.0067 |         29 |        30 |
| breeds_entity30 | ward_joint   | dino          | acc      |  0.0106 |  0.0026 |  0.0196 |         19 |        30 |
| breeds_entity30 | ward_joint   | dino          | ap       |  0.0693 |  0.0565 |  0.0836 |         30 |        30 |
| breeds_entity30 | conditional  | ward_joint    | acc      |  0.0020 | -0.0001 |  0.0044 |         21 |        30 |
| breeds_entity30 | conditional  | ward_joint    | ap       |  0.0004 |  0.0001 |  0.0008 |         21 |        30 |
| breeds_entity30 | ward_joint   | shuffled      | acc      |  0.0061 |  0.0008 |  0.0116 |         19 |        30 |
| breeds_entity30 | ward_joint   | shuffled      | ap       |  0.0249 |  0.0200 |  0.0301 |         30 |        30 |
| breeds_living17 | pooled_joint | pooled_concat | acc      |  0.0007 |  0.0001 |  0.0012 |          9 |        17 |
| breeds_living17 | pooled_joint | pooled_concat | ap       |  0.0134 |  0.0107 |  0.0164 |         17 |        17 |
| breeds_living17 | ward         | pooled        | acc      |  0.0037 | -0.0007 |  0.0092 |          6 |        17 |
| breeds_living17 | ward         | pooled        | ap       |  0.0024 | -0.0008 |  0.0068 |          7 |        17 |
| breeds_living17 | ward_concat  | pooled_concat | acc      |  0.0035 | -0.0005 |  0.0085 |          9 |        17 |
| breeds_living17 | ward_concat  | pooled_concat | ap       |  0.0012 | -0.0001 |  0.0031 |         10 |        17 |
| breeds_living17 | ward_joint   | pooled_joint  | acc      |  0.0033 | -0.0004 |  0.0080 |          8 |        17 |
| breeds_living17 | ward_joint   | pooled_joint  | ap       |  0.0013 | -0.0000 |  0.0029 |          8 |        17 |
| breeds_living17 | ward_joint   | ward_concat   | acc      |  0.0005 | -0.0003 |  0.0013 |          6 |        17 |
| breeds_living17 | ward_joint   | ward_concat   | ap       |  0.0135 |  0.0105 |  0.0169 |         17 |        17 |
| breeds_living17 | ward_joint   | dino          | acc      |  0.0240 | -0.0024 |  0.0633 |          9 |        17 |
| breeds_living17 | ward_joint   | dino          | ap       |  0.0578 |  0.0405 |  0.0761 |         16 |        17 |
| breeds_living17 | conditional  | ward_joint    | acc      |  0.0012 |  0.0004 |  0.0020 |          8 |        17 |
| breeds_living17 | conditional  | ward_joint    | ap       |  0.0035 |  0.0023 |  0.0047 |         17 |        17 |
| breeds_living17 | ward_joint   | shuffled      | acc      |  0.0016 |  0.0002 |  0.0031 |          8 |        17 |
| breeds_living17 | ward_joint   | shuffled      | ap       |  0.0176 |  0.0145 |  0.0208 |         17 |        17 |
| cifar100        | pooled_joint | pooled_concat | acc      |  0.0007 | -0.0001 |  0.0015 |         11 |        20 |
| cifar100        | pooled_joint | pooled_concat | ap       |  0.0170 |  0.0145 |  0.0196 |         20 |        20 |
| cifar100        | ward         | pooled        | acc      | -0.0069 | -0.0136 | -0.0009 |          9 |        20 |
| cifar100        | ward         | pooled        | ap       | -0.0066 | -0.0137 |  0.0001 |          9 |        20 |
| cifar100        | ward_concat  | pooled_concat | acc      | -0.0049 | -0.0097 | -0.0004 |         10 |        20 |
| cifar100        | ward_concat  | pooled_concat | ap       | -0.0042 | -0.0089 |  0.0004 |         10 |        20 |
| cifar100        | ward_joint   | pooled_joint  | acc      | -0.0063 | -0.0108 | -0.0021 |          6 |        20 |
| cifar100        | ward_joint   | pooled_joint  | ap       | -0.0039 | -0.0084 |  0.0005 |          9 |        20 |
| cifar100        | ward_joint   | ward_concat   | acc      | -0.0007 | -0.0020 |  0.0005 |          6 |        20 |
| cifar100        | ward_joint   | ward_concat   | ap       |  0.0173 |  0.0145 |  0.0202 |         20 |        20 |
| cifar100        | ward_joint   | dino          | acc      |  0.0050 | -0.0069 |  0.0182 |         10 |        20 |
| cifar100        | ward_joint   | dino          | ap       |  0.1074 |  0.0865 |  0.1284 |         20 |        20 |
| cifar100        | conditional  | ward_joint    | acc      |  0.0010 |  0.0002 |  0.0017 |         12 |        20 |
| cifar100        | conditional  | ward_joint    | ap       |  0.0044 |  0.0034 |  0.0055 |         20 |        20 |
| cifar100        | ward_joint   | shuffled      | acc      |  0.0021 | -0.0021 |  0.0061 |         15 |        20 |
| cifar100        | ward_joint   | shuffled      | ap       |  0.0396 |  0.0342 |  0.0448 |         20 |        20 |
| maskcon_new     | pooled_joint | pooled_concat | acc      |  0.0130 |  0.0034 |  0.0230 |          6 |         8 |
| maskcon_new     | pooled_joint | pooled_concat | ap       |  0.0100 |  0.0064 |  0.0144 |          8 |         8 |
| maskcon_new     | ward         | pooled        | acc      | -0.0049 | -0.0155 |  0.0047 |          4 |         8 |
| maskcon_new     | ward         | pooled        | ap       | -0.0062 | -0.0124 | -0.0001 |          1 |         8 |
| maskcon_new     | ward_concat  | pooled_concat | acc      |  0.0063 | -0.0010 |  0.0131 |          5 |         8 |
| maskcon_new     | ward_concat  | pooled_concat | ap       | -0.0035 | -0.0080 |  0.0007 |          2 |         8 |
| maskcon_new     | ward_joint   | pooled_joint  | acc      | -0.0013 | -0.0158 |  0.0086 |          4 |         8 |
| maskcon_new     | ward_joint   | pooled_joint  | ap       | -0.0038 | -0.0087 |  0.0004 |          2 |         8 |
| maskcon_new     | ward_joint   | ward_concat   | acc      |  0.0053 | -0.0038 |  0.0149 |          5 |         8 |
| maskcon_new     | ward_joint   | ward_concat   | ap       |  0.0096 |  0.0067 |  0.0126 |          8 |         8 |
| maskcon_new     | ward_joint   | dino          | acc      |  0.0421 |  0.0246 |  0.0615 |          8 |         8 |
| maskcon_new     | ward_joint   | dino          | ap       |  0.0519 |  0.0380 |  0.0653 |          8 |         8 |
| maskcon_new     | conditional  | ward_joint    | acc      | -0.0007 | -0.0107 |  0.0094 |          2 |         8 |
| maskcon_new     | conditional  | ward_joint    | ap       | -0.0008 | -0.0012 | -0.0005 |          0 |         8 |
| maskcon_new     | ward_joint   | shuffled      | acc      |  0.0100 |  0.0019 |  0.0180 |          6 |         8 |
| maskcon_new     | ward_joint   | shuffled      | ap       |  0.0143 |  0.0108 |  0.0184 |          8 |         8 |

## Fraction of seeds using fallback counts

| dataset         |   0 |   1 |   2 |
|:----------------|----:|----:|----:|
| breeds_entity30 |   0 |   0 |   0 |
| breeds_living17 |   0 |   0 |   0 |
| cifar100        |   0 |   0 |   0 |
| maskcon_new     |   0 |   0 |   0 |
