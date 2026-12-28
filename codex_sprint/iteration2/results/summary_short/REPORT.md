# Exploratory CPU validation

Seed 0. Twenty epochs. Train only, evaluated on val. All arms use identical Ward readout counts. The consensus loss mixes prototype and tree agreement with equal weights. These runs are separate from the official 100-epoch experiment.

| dataset     | method   | arm       |    acc |     ap |   coverage |   coarse |   recall1 |    ari |    d01 |    d12 |   pr_subclass |
|:------------|:---------|:----------|-------:|-------:|-----------:|---------:|----------:|-------:|-------:|-------:|--------------:|
| cifar100    | concat   | consensus | 0.9019 | 0.8534 |     0.9800 |   0.9696 |    0.9264 | 0.7976 | 0.7047 | 0.9389 |       27.6897 |
| cifar100    | concat   | pooled    | 0.9214 | 0.8651 |     0.9800 |   0.9666 |    0.9361 | 0.8394 | 0.6970 | 0.9645 |       23.1792 |
| cifar100    | concat   | ward      | 0.9148 | 0.8616 |     0.9800 |   0.9678 |    0.9336 | 0.8242 | 0.6982 | 0.9637 |       23.4723 |
| cifar100    | head     | consensus | 0.8951 | 0.8512 |     0.9800 |   0.9682 |    0.9210 | 0.7845 | 0.6792 | 0.9554 |       31.1841 |
| cifar100    | head     | pooled    | 0.9149 | 0.8677 |     0.9800 |   0.9617 |    0.9320 | 0.8290 | 0.6663 | 1.0048 |       22.2461 |
| cifar100    | head     | ward      | 0.9109 | 0.8629 |     0.9800 |   0.9650 |    0.9310 | 0.8163 | 0.6685 | 1.0033 |       22.6627 |
| maskcon_new | concat   | consensus | 0.8198 | 0.8291 |     0.8759 |   0.9537 |    0.8545 | 0.7240 | 0.4192 | 0.8899 |        2.5890 |
| maskcon_new | concat   | pooled    | 0.8333 | 0.8345 |     0.8739 |   0.9537 |    0.8585 | 0.7523 | 0.4207 | 0.9040 |        2.5438 |
| maskcon_new | concat   | ward      | 0.8433 | 0.8345 |     0.8944 |   0.9579 |    0.8524 | 0.7620 | 0.4232 | 0.9031 |        2.5405 |
| maskcon_new | head     | consensus | 0.8218 | 0.8239 |     0.8674 |   0.9529 |    0.8599 | 0.7263 | 0.4290 | 0.8992 |        2.6424 |
| maskcon_new | head     | pooled    | 0.8395 | 0.8299 |     0.8928 |   0.9541 |    0.8583 | 0.7572 | 0.4313 | 0.9263 |        2.5744 |
| maskcon_new | head     | ward      | 0.8359 | 0.8236 |     0.9050 |   0.9542 |    0.8418 | 0.7428 | 0.4360 | 0.9245 |        2.5686 |
