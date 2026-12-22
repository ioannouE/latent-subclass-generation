# ksub: known-K subclass baseline

Method: `lsgen/methods/repr/ksub/`, `scripts/train_ksub.py`, `configs/ksub_{cifar100,maskcon_new}.yaml`. **Uses K**: the number of subclasses K_c
per coarse class is given (`lsgen.data.labels.coarse_classes`); fine labels are otherwise used only for evaluation. Each dataset's conflicting images
(CIFAR-100: `data/cifar100/splits/exclude.txt`, 90 images; Stanford Cars, `maskcon_new` scheme: `data/splits/exclude_maskcon_new.txt`, 211 images) are left out of every run.
No tuning: the defaults below were fixed before any run; `val` is only monitored (coarse kNN), `test` is scored once.

| | CIFAR-100 | Stanford Cars |
|---|---|---|
| coarse / subclass | 20 superclasses / 100 classes, K_c = 5 | `maskcon_new`: 8 body types / 196 official classes, K_c = 6-50 |
| batch (P classes x m images) | 20 x 16 | 8 x 32 |
| features | frozen DINOv3-L, native 32 px | frozen DINOv3-L, bbox15_256 |

## Method
- **Head**: geosub's residual head z = norm(f + g(f)) (imported from `lsgen/methods/geosub/model.py`), last layer zero-initialised so z = f
  before training; f = cached, L2-normalised frozen features of the clean images (no augmented views).
- **Prototypes**: K_c per class, k-means (n_init 10, seed = run seed) on the frozen train features of the class; not learnable. After each step
  each prototype moves by EMA (momentum 0.99) towards the r-weighted mean of the batch embeddings, then is re-normalised.
- **Soft assignment**: r_i = softmax_g cos(z_i, mu_{c_i,g}) / tau_a over the prototypes of the image's own class; recomputed every step, no gradient.
- **Loss** L = L_coarse + lambda_sub L_sub + lambda_var L_var:
  - L_coarse: SupCon on the coarse labels (`supcon_loss`, temperature 0.1);
  - L_sub: for anchor i, softmax of z_i . z_j / tau over the other images j of its class, cross-entropy against w_ij / sum_j w_ij with
    w_ij = r_i . r_j; other classes are not in this term;
  - L_var: per (class, prototype) with sum_i r_ig >= 2 in the batch, relu(1 - tr Cov_r(z) / tr Cov_r(f)), averaged.
- Defaults: tau 0.1, tau_a 0.05, lambda_sub = lambda_var = 1; AdamW (lr 1e-3, wd 0.05), 5 warm-up epochs then cosine, 100 epochs, g width 2048
  (geosub's). An epoch is N / (P m) class-balanced batches.

| run | terms |
|---|---|
| `frozen` | none: k-means with K_c on f (z = f) |
| `coarse` | L_coarse |
| `sub` | L_coarse + L_sub |
| `full` | L_coarse + L_sub + L_var |

## Evaluation
R1-R5 on test embeddings z (`scripts/eval_representation.py`; `frozen` = the backbone's own row), and the Hungarian ACC of the model's own final
assignment argmax_g r_ig per class with K_c >= 2 ("ACC own"; `frozen`: nearest normalised k-means centroid by cosine). `scripts/summarize_ksub.py` writes
`<reports_root>/ksub/summary.md` (run x {kNN coarse, ACC oracle K, NMI, d0/d1, d1/d2, var ratio, ARI boot, ACC own}, mean ± std over seeds 0-2,
and the per-class table) with provenance.

## Commands (per dataset; `maskcon_new` instead of `cifar100` for Stanford Cars)
```
CONFIG=configs/ksub_cifar100.yaml sbatch slurm/train_ksub.sh                  # GPU: k-means + 3 trained methods x 3 seeds
CONFIG=configs/eval_repr_ksub_cifar100.yaml sbatch slurm/eval_representation.sh  # CPU: R1-R5, ~25 min per encoder (10 encoders)
python scripts/summarize_ksub.py --config configs/ksub_cifar100.yaml          # CPU, seconds: reports/cifar100/ksub/summary.md
```

## Assumptions
- No augmentation: f are the clean cached features, on both datasets (CIFAR-100 has no cached views; the `maskcon_new` DINOv3-L views
  used by geosub exist but are not used, to keep the two benchmarks alike).
- K_c = number of hidden subclasses per coarse class over all splits: `hierarchy.csv` for `make` / `cifar100`, the body-type mapping
  (`data/maskcon_coarse.csv`) for `maskcon_new`.
- Stanford Cars batches are 8 x 32 (every body type, batch 256) rather than 16 x 16: there are only 8 coarse classes.
- (`make` scheme only) For K_c = 1 makes the single prototype gets r = 1: L_sub is then plain within-class SupCon and L_var a class-level floor.

## Results (test, DINOv3-L, seeds 0-2; `reports/ksub/summary.md`, `reports/cifar100/ksub/summary.md`)
Stanford Cars here is the earlier `make` scheme run (`configs/ksub_cars.yaml`, superseded by `maskcon_new`, below).
Conflicting images excluded: Stanford Cars 154 (`make` list), CIFAR-100 90. Mean ± std over seeds; full tables, per-class results and provenance in the summaries.

| | Cars ACC oracle K | Cars ACC own | Cars d1/d2 | CIFAR ACC oracle K | CIFAR ACC own | CIFAR d1/d2 | kNN coarse (Cars / CIFAR) |
|---|---|---|---|---|---|---|---|
| frozen | **0.782** | **0.787 ± 0.003** | 0.709 | **0.892** | **0.902** | 0.921 | 0.973 / 0.964 |
| coarse | 0.410 ± 0.008 | 0.549 ± 0.010 | 0.057 | 0.224 | 0.229 | 0.063 | 0.988 / 0.970 |
| sub | 0.411 ± 0.002 | 0.581 ± 0.012 | 0.052 | 0.224 | 0.230 | 0.062 | 0.988 / 0.970 |
| full | 0.543 ± 0.011 | 0.460 ± 0.007 | 0.489 | 0.269 ± 0.005 | 0.233 | 0.556 | 0.971 / 0.971 |

**Every trained run destroys the subclass structure of the frozen features.** On CIFAR-100 it falls to chance (Hungarian ACC with 5 balanced
classes ~0.2).
- L_coarse collapses each class: SupCon and L_sub both end at log 15 = 2.708 (each anchor has 15 same-class candidates in the batch), the value
  for all same-class images at one point. d1/d2 drops from 0.71 / 0.92 to 0.06, and var ratio (within-subclass / within-class spread) goes to 0.93 / 0.98.
- L_sub does not resist this. r is computed from the collapsing z, so all images of a class get the same r, w_ij becomes uniform and the
  collapsed state is optimal for L_sub too. On CIFAR it starts at 2.21 and rises to 2.708.
- L_var restores spread (d1/d2 0.49 / 0.56) but not subclass structure: var ratio 0.95 / 0.99, so the restored spread is not aligned with
  the subclasses. ACC oracle K recovers only partly on Cars and stays at chance on CIFAR.
- Seed variation is small (std <= 0.012), so these results do not depend on the seed.

## Without L_coarse (test, DINOv3-L, seeds 0-2; `reports/ksub_maskcon_new/summary.md`, `reports/cifar100/ksub/summary.md`)
`sub_only` = L_sub; `sub_var` = L_sub + L_var. Stanford Cars on `maskcon_new` (211 conflicting images excluded), CIFAR-100 (90 excluded).

| | Cars ACC oracle K | Cars ACC own | Cars kNN coarse | CIFAR ACC oracle K | CIFAR ACC own | CIFAR ARI boot | CIFAR kNN coarse |
|---|---|---|---|---|---|---|---|
| frozen | **0.800** | **0.792 ± 0.002** | **0.944** | 0.892 | 0.902 | 0.891 | **0.964** |
| sub_only | 0.605 ± 0.014 | 0.528 ± 0.047 | 0.935 ± 0.006 | 0.575 ± 0.117 | 0.249 ± 0.017 | 0.738 ± 0.064 | 0.865 ± 0.019 |
| sub_var | 0.653 ± 0.004 | 0.610 ± 0.013 | 0.908 ± 0.009 | **0.917 ± 0.002** | **0.917 ± 0.002** | **0.994 ± 0.001** | 0.960 ± 0.001 |

- **CIFAR-100, `sub_var`: the first run above frozen.** ACC oracle K +0.025 and ACC own +0.015, with std 0.002 over seeds. The
  clustering is far more stable (ARI boot 0.994 vs 0.891), and coarse kNN is about level (-0.004). d1/d2 = 1.07: superclasses are no longer
  further apart than their subclasses, which is expected with no between-class term.
- **CIFAR-100, `sub_only`: still unstable.** L_sub drifts towards its collapsed value (training log), ACC own is at chance and the spread across
  seeds is large: L_var is needed.
- **Stanford Cars `maskcon_new`: both runs below frozen** (ACC oracle K -0.15 / -0.19, ACC own -0.18 / -0.26). The loss is in the large
  body types (Sedan K_c 50: 0.73 -> 0.45; SUV 36: 0.82 -> 0.48). The small ones are level or better (Wagon 6, Hatchback 14, Van 13:
  0.70 vs 0.68). Prototypes do not die (`sub_var` uses 49/50 on Sedan), so the clusters exist but do not follow the subclasses. Likely cause
  (not tested): with 32 images per body type in a batch and up to 50 subclasses, most subclasses have 0-1 images per batch, so L_sub
  rarely sees a same-subclass pair. CIFAR-100 has about 3 per subclass (16 images, K_c = 5).

## Weak L_coarse (`sub_var_coarse01` = 0.1 L_coarse + L_sub + L_var; weight fixed in advance, geosub's val choice, not tuned)
Full comparison tables with every representation method: `reports/cifar100/summary.md`, `reports/repr_maskcon_new/summary.md` (ksub section).

| | ACC oracle K | ACC own | ACC K-hat | probe coarse | kNN coarse | d1/d2 |
|---|---|---|---|---|---|---|
| CIFAR-100 frozen DINOv3-L | 0.892 | 0.902 | 0.778 | 0.966 | 0.964 | 0.921 |
| CIFAR-100 `sub_var` | 0.917 ± 0.002 | 0.917 ± 0.002 | 0.917 | 0.338 | 0.960 | 1.074 |
| CIFAR-100 `sub_var_coarse01` | **0.919 ± 0.001** | **0.918 ± 0.001** | **0.918** | 0.951 | **0.968** | 0.998 |
| Cars frozen DINOv3-L | **0.800** | **0.792** | **0.660** | 0.973 | 0.944 | 0.877 |
| Cars `sub_var` | 0.653 ± 0.004 | 0.610 ± 0.013 | 0.580 | 0.445 | 0.908 | 1.029 |
| Cars `sub_var_coarse01` | 0.652 ± 0.011 | 0.588 ± 0.006 | 0.548 | **0.979** | **0.973** | 0.851 |

- **The weak L_coarse restores the coarse structure without collapse,** on both datasets: L_coarse ends at 5.56 / 5.82, far from the collapsed 2.71 / 3.43.
- **CIFAR-100: `sub_var_coarse01` is the best row of the table.** It keeps the subclass gain of `sub_var` and recovers the linear coarse probe (0.338 -> 0.951).
- **Stanford Cars: the subclasses are still worse than frozen.** Body types with K_c <= 14 are level with frozen (Hatchback, Wagon, Van); those
  with K_c 18-50 lose 0.12-0.31 ACC oracle K (Sedan 0.73 -> 0.52, SUV 0.82 -> 0.53). That fits the batch-coverage explanation above.

## Batch size (4x batch, same number of optimiser steps; `configs/ksub_{maskcon_new_b1024,cifar100_b1280}.yaml`)
Diagnostic of the batch-coverage explanation, compared on test; the batch size still has to be chosen on val. Full tables with every method:
`reports/repr_maskcon_new/summary.md` (ksub section) and `reports/cifar100/summary.md`.

| | ACC oracle K | ACC own | ACC K-hat | ARI boot | kNN coarse | probe coarse |
|---|---|---|---|---|---|---|
| Cars frozen DINOv3-L | **0.800** | 0.792 | 0.660 | 0.874 | 0.944 | 0.973 |
| Cars `sub_var`, batch 256 / 1024 | 0.653 / 0.796 | 0.610 / **0.795** | 0.580 / **0.743** | 0.805 / **0.973** | 0.908 / 0.951 | 0.445 / 0.498 |
| Cars `sub_var_coarse01`, batch 256 / 1024 | 0.652 / 0.788 | 0.588 / 0.790 | 0.548 / 0.734 | 0.741 / 0.953 | 0.973 / **0.985** | **0.979** / 0.925 |
| CIFAR frozen DINOv3-L | 0.892 | 0.902 | 0.778 | 0.891 | 0.964 | **0.966** |
| CIFAR `sub_var`, batch 320 / 1280 | 0.917 / 0.912 | 0.917 / 0.912 | 0.917 / 0.912 | **0.994** / 0.992 | 0.960 / 0.954 | 0.338 / 0.478 |
| CIFAR `sub_var_coarse01`, batch 320 / 1280 | **0.919** / 0.912 | **0.918** / 0.911 | **0.918** / 0.911 | 0.990 / 0.988 | **0.968** / 0.967 | 0.951 / 0.909 |

- **The batch-coverage explanation holds.** On Stanford Cars, batch 1024 brings ACC oracle K from 0.65 to 0.79-0.80, level with frozen DINOv3-L.
  The gain is in the body types with many subclasses (Sedan 0.45 -> 0.74, SUV 0.48 -> 0.86).
- **Label-free clustering improves on Cars:** ACC K-hat 0.743 and ARI boot 0.973 are the best of the maskcon_new table.
- **On CIFAR-100 (about 3 images per subclass already at batch 320), a larger batch costs a little:** -0.005 to -0.007 ACC.
- **What sets the batch:** what matters is enough images per subclass in a batch, which depends on K_c. A pseudo-subclass-stratified sampler
  would give that at a fixed batch size.

## Prototype staleness (train ARI per epoch; `configs/ksub_{maskcon_new,maskcon_new_b1024,cifar100}_ari.yaml`, code `c1a11d1`)
Diagnostic of whether the EMA prototypes keep up with z, i.e. whether re-running k-means each epoch would change anything. Training is
identical to `configs/ksub_{maskcon_new,cifar100}.yaml` (batch 256 / 320), with `sub_var` and `sub_var_coarse01`, seed 0 only and their own run tags (`_ari`).
At the end of every epoch (`ari_every: 1`, `assignment_ari`), on train, per class with K_c >= 2 and then averaged over classes, the
current assignment argmax_g r_ig (z to the EMA prototypes) is compared with (a) a fresh k-means on z (`init_prototypes`, n_init 10, run
seed) and (b) the initial k-means on f. This is monitoring only: nothing feeds back into training. Conflicting images excluded: Stanford Cars 211
(`maskcon_new` list), CIFAR-100 90. Slurm jobs 412808 / 412810; per-epoch values in `reports/ksub_ari/ari_per_epoch.csv`.

| epoch | Cars `sub_var` fresh / initial | Cars `sub_var_coarse01` fresh / initial | CIFAR `sub_var` fresh / initial | CIFAR `sub_var_coarse01` fresh / initial |
|---|---|---|---|---|
| 1 | 0.89 / 0.99 | 0.91 / 0.97 | 0.95 / 0.93 | 0.95 / 0.94 |
| 10 | 0.89 / 0.90 | 0.90 / 0.91 | 0.999 / 0.88 | 0.99 / 0.88 |
| 20 | 0.81 / 0.85 | 0.79 / 0.84 | 1.000 / 0.88 | 0.99 / 0.88 |
| 50 | 0.69 / 0.70 | 0.67 / 0.69 | 1.000 / 0.88 | 0.99 / 0.88 |
| 100 | 0.72 / 0.66 | 0.66 / 0.64 | 1.000 / 0.88 | 0.99 / 0.88 |

- **CIFAR-100: the EMA prototypes track z.** Agreement with a fresh k-means is above 0.99 from epoch 5 on (`sub_var`: exactly 1 from epoch 21).
  The assignments move away from the frozen k-means in the first ~10 epochs (ARI 0.88), then stay fixed. Re-clustering would change nothing.
- **Stanford Cars, batch 256: they do not.** Agreement with a fresh k-means falls from about 0.9 to 0.65-0.72 by epoch 50 and does not
  settle. About 0.9 is k-means' own noise floor here: at epoch 1 z is still almost f, and the frozen ARI boot is 0.874.
- **The existing test reports locate the gap.** "ACC oracle K" is a fresh k-means on z, "ACC own" the EMA assignment. At batch 256
  (`reports/ksub_maskcon_new/per_class.csv`) the gap oracle - own is in the body types with many subclasses: Sedan +0.14 / +0.26, SUV
  +0.09 / +0.16, Coupe +0.07 / +0.05, Cab +0.06 / +0.06 (`sub_var` / `sub_var_coarse01`); about 0 for K_c <= 14. At batch 1024
  (`reports/ksub_maskcon_new_b1024/per_class.csv`) it is at most 0.02 in every body type except Wagon (`sub_var_coarse01` -0.06). This is
  test-split analysis of runs that already existed, not a model choice.
- **The stale readout is only a small part of the Cars loss.** At batch 256 even a fresh k-means on z gives Sedan 0.45 against frozen
  0.73, so most of the damage is in z itself. Likely cause (not tested): the stale prototypes give the wrong r, and L_sub / L_var then train z
  towards the wrong groups. Re-clustering during training tests this (next section).
- **Stanford Cars, batch 1024 (`configs/ksub_maskcon_new_b1024_ari.yaml`, job 421836): they do.** Logged every 4 epochs (`ari_every: 4`)
  = every 28 steps, the same step grid as batch 256. Agreement with a fresh k-means rises from 0.90 / 0.89 (first log) to 0.95 / 0.93
  by step 280 and stays there to the end (0.957 / 0.928 at step 2,800, `sub_var` / `sub_var_coarse01`); agreement with the initial
  k-means stays at 0.93 / 0.92: at batch 1024 the clusters barely move from the frozen ones. Staleness is a batch-256 problem.

## Re-clustering every epoch (`configs/ksub_{maskcon_new,cifar100}_recluster.yaml`; test, DINOv3-L, seeds 0-2)
Variant (`recluster_every: 1`): at the end of every epoch the prototypes are reset to a fresh k-means on z (`init_prototypes`, n_init 10,
run seed); EMA in between, as before. Otherwise identical to `configs/ksub_{maskcon_new,cifar100}.yaml` (batch 256 / 320). Fixed in advance,
not tuned. The last reset follows the last epoch, so ACC own is the assignment of a k-means on train z. R1-R5:
`configs/eval_repr_ksub_{maskcon_new,cifar100}_recluster.yaml`; summaries `reports/ksub_maskcon_new_recluster/summary.md`,
`reports/cifar100/ksub_recluster/summary.md` (per class: `per_class.csv`). Slurm jobs 421857 (Cars), 421859 / 421860 (CIFAR-100).
Conflicting images excluded: Stanford Cars 211 (`maskcon_new` list), CIFAR-100 90. Run from uncommitted code on top of `734259f`
(summaries record `734259f-dirty`); committed unchanged afterwards.

| | ACC oracle K | ACC own | ARI boot | kNN coarse |
|---|---|---|---|---|
| Cars frozen DINOv3-L | 0.800 | 0.792 | 0.874 | 0.944 |
| Cars `sub_var`: batch 256 EMA / batch 1024 EMA / batch 256 re-cluster | 0.653 / 0.796 / **0.810 ± 0.007** | 0.610 / 0.795 / **0.810** | 0.805 / **0.973** / 0.941 | 0.908 / 0.951 / 0.929 |
| Cars `sub_var_coarse01`: same | 0.652 / 0.788 / **0.810 ± 0.008** | 0.588 / 0.790 / **0.811** | 0.741 / 0.953 / 0.927 | 0.973 / **0.985** / 0.978 |
| CIFAR frozen DINOv3-L | 0.892 | 0.902 | 0.891 | 0.964 |
| CIFAR `sub_var`: batch 320 EMA / batch 1280 EMA / batch 320 re-cluster | **0.917** / 0.912 / 0.909 ± 0.001 | **0.917** / 0.912 / 0.910 | **0.994** / 0.992 / 0.992 | 0.960 / 0.954 / 0.959 |
| CIFAR `sub_var_coarse01`: same | **0.919** / 0.912 / 0.911 ± 0.000 | **0.918** / 0.911 / 0.911 | 0.990 / 0.988 / 0.991 | **0.968** / 0.967 / **0.968** |

- **Stanford Cars: re-clustering fixes batch 256.** ACC oracle K 0.65 -> 0.81, slightly above batch 1024 (0.79-0.80) and the first ksub rows
  above frozen DINOv3-L (+0.010, about 1.5 std). The gain is in the body types with many subclasses: Sedan 0.45 -> 0.76 (frozen 0.73), SUV
  0.48 -> 0.85 (frozen 0.82), Cab 0.65 -> 0.78 (frozen 0.72) (`sub_var`). Hatchback (0.96) and Convertible (0.79) stay below frozen (0.99 / 0.84),
  as at batch 1024. Clustering is less stable than at batch 1024 (ARI boot 0.94 vs 0.97).
- **So on Cars the batch-256 loss came from stale prototypes**, not from too few same-subclass pairs per batch: with fresh prototypes, batch
  256 does as well as batch 1024.
- **CIFAR-100: re-clustering costs a little** (-0.008 ACC, std <= 0.002) but stays well above frozen. The EMA prototypes already tracked z
  (ARI 1.0, above), so a fresh k-means each epoch only adds k-means noise.
- **No single setting is best on both datasets** (re-cluster on Cars, EMA at the small batch on CIFAR-100). These are test numbers: the
  choice between EMA / re-cluster and the batch size still has to be made on val.

## Unknown K: plug-in K-hat (`configs/ksub_{maskcon_new,cifar100}_khat.yaml`)
First K-unknown baseline: the re-clustering variant above, unchanged, except that the true K_c is never read (`k: khat`). Per seed, a
label-free K-hat per coarse class is estimated once on the frozen train features (`estimate_k`: R2's own K-hat estimator, silhouette sweep
over K = 2..k_max with gap-statistic fallback, on per-class PCA-50) and used for the whole run, including every re-clustering. `k_max` = 60 on
both datasets, fixed in advance; it lies above the largest K_c (50, Sedan), and R2's eval K-hat keeps its own cap of 25. `frozen` = k-means with
K-hat on f. This measures how much of the known-K result survives a realistic K error. The K used per run is stored in `repr_models/<run>.pt` and
the feature JSONs; `scripts/summarize_ksub.py` reports it per class with K err = mean |K - K_c|. ACC oracle K (R2) still scores z with
the true K_c (evaluation only); ACC own is the run's own K-hat clustering. Conflicting images excluded as above (Cars 211, CIFAR-100 90).
```
CONFIG=configs/ksub_maskcon_new_khat.yaml METHODS="frozen sub_var" sbatch slurm/train_ksub.sh   # and METHODS=sub_var_coarse01; cifar100 alike
CONFIG=configs/eval_repr_ksub_maskcon_new_khat.yaml sbatch slurm/eval_representation.sh
python scripts/summarize_ksub.py --config configs/ksub_maskcon_new_khat.yaml
```

Results (test; git `1862299-dirty`; summaries `reports/ksub_maskcon_new_khat/summary.md`, `reports/cifar100/ksub_khat/summary.md`, per class
`per_class.csv` there). K-hat depends only on the seed's frozen train features, so every method of a seed uses the same K. Conflicting images
excluded (Cars 211, CIFAR-100 90).

| | ACC oracle K: K-hat run / known-K re-cluster | ACC own: K-hat run / known-K re-cluster | ARI boot: K-hat / known K | kNN coarse | K err |
|---|---|---|---|---|---|
| Cars frozen DINOv3-L | 0.800 / 0.800 | 0.719 / 0.792 | 0.874 / 0.874 | 0.944 | 5.4 |
| Cars `sub_var` | 0.764 / **0.810** | 0.717 / **0.810** | 0.870 / 0.941 | 0.931 | 5.4 |
| Cars `sub_var_coarse01` | 0.767 / **0.810** | 0.721 / **0.811** | 0.861 / 0.927 | 0.978 | 5.4 |
| CIFAR frozen DINOv3-L | 0.892 / 0.892 | 0.720 / 0.902 | 0.891 / 0.891 | 0.964 | 3.05 |
| CIFAR `sub_var` | 0.847 / **0.909** | 0.718 / **0.910** | 0.910 / 0.992 | 0.955 | 3.05 |
| CIFAR `sub_var_coarse01` | 0.850 / **0.911** | 0.725 / **0.911** | 0.912 / 0.991 | 0.965 | 3.05 |

- **With an estimated K the gain over frozen is gone on both datasets.** ACC oracle K (z scored with the true K_c) falls below frozen
  DINOv3-L (Cars -0.03, CIFAR-100 -0.04), and the runs' own K-hat clustering is no better than k-means with K-hat on f (ACC own 0.72 throughout).
- **Underestimating K is what hurts; overestimating is roughly harmless.** Training with too few prototypes merges subclasses in z:
  Cab (K-hat 6.7 vs K_c 18) 0.718 -> 0.526 ACC oracle K (`sub_var_coarse01` vs frozen), Wagon (5 vs 6) 0.846 -> 0.798; CIFAR-100
  aquatic_mammals and trees (K-hat 2 vs 5) 0.830 -> 0.421 and 0.603 -> 0.439, small_mammals (3) 0.844 -> 0.609. Classes with K-hat > K_c
  are level or better (Sedan 47 vs 50: 0.732 -> 0.762; CIFAR insects 12.7: 0.920 -> 0.970, large_man-made_outdoor_things 7: 0.910 -> 0.966).
- On Cab the K-hat clusters follow the car make rather than the subclass (`reports/ksub_maskcon_new_compare/summary.md`).
- So an unknown-K ksub needs a K estimate that errs high, or an assignment that can split clusters during training; K-hat on frozen features is not enough.

## Diffusion-map re-clustering and loss-weight grid (`configs/ksub_maskcon_new_recluster_diff.yaml`, `configs/ksub_{maskcon_new,cifar100}_grid.yaml`)
Both start from the known-K re-clustering variant (batch 256 / 320, reset every epoch), are trained on train and scored on test; settings fixed
in advance. No setting is selected on test: every grid setting is reported (sensitivity table).
- **Diffusion maps** (Stanford Cars only): the initial and re-clustered prototypes are the means of diffusion-map spectral clusters (K_c clusters on
  the class's PCA-50, n_neighbors 15, t 1: R2's diffusion row) instead of k-means centroids. `frozen` = diffusion maps with K_c on f.
- **Grid**: lambda_sub in {1, 2} x lambda_coarse in {0.1, 0.3} x var_floor in {0.25, 0.5, 0.75}, lambda_var = 1, k-means re-clustering.
  `var_floor` is the level of L_var's hinge, relu(var_floor - tr Cov_r(z) / tr Cov_r(f)) per soft subclass: 1 (every earlier run) keeps each
  pseudo-subclass at least as spread as in the frozen features; 0.5 lets it shrink to half its frozen variance. var_floor 1 with lambda_sub 1,
  lambda_coarse 0.1 is `sub_var_coarse01` of `configs/ksub_{maskcon_new,cifar100}_recluster.yaml`.
Conflicting images excluded as above (Cars 211, CIFAR-100 90).

Results (test; git `1862299-dirty`; slurm jobs 432307 / 432308 / 432309 (diffusion), 432293-432305 and 432299 / 432306 (grid); summaries
`reports/ksub_maskcon_new_recluster_diff/summary.md`, `reports/ksub_maskcon_new_grid/summary.md`, `reports/cifar100/ksub_grid/summary.md`).

**Diffusion maps vs k-means (Stanford Cars).**

| | ACC oracle K | NMI | d0/d1 | d1/d2 | var ratio | ARI boot | ACC own |
|---|---|---|---|---|---|---|---|
| frozen DINOv3-L (own: k-means / diffusion) | 0.800 | 0.886 | 0.415 | 0.877 | 0.429 | 0.874 | 0.792 / **0.829** |
| `sub_var`, k-means / diffusion | 0.810 / 0.811 | 0.890 / 0.888 | 0.401 / 0.403 | 1.032 / 1.032 | 0.415 / 0.417 | 0.941 / **0.954** | 0.810 / 0.820 |
| `sub_var_coarse01`, k-means / diffusion | 0.810 / **0.819** | 0.886 / **0.892** | 0.480 / 0.479 | 0.927 / 0.925 | 0.495 / 0.494 | 0.927 / 0.950 | 0.811 / 0.825 |

- **Diffusion re-clustering is a small, consistent gain:** +0.009 ACC oracle K for `sub_var_coarse01` (seed std 0.007-0.008), ARI boot
  +0.013 / +0.023; R3 / R4 are unchanged. Per class it helps Hatchback (0.92-0.96 -> 0.995) and SUV (0.85-0.87 -> 0.88-0.91) and hurts Coupe
  (0.79-0.80 -> 0.75-0.76).
- **Diffusion maps on the frozen features alone give the best own assignment** (ACC own 0.829, above every trained run): on Cars the clustering
  algorithm matters about as much as the trained head. Not run on CIFAR-100.

**Loss-weight grid** (mean over seeds 0-2; reference var_floor 1 = `sub_var_coarse01` re-cluster above: Cars 0.810 / d0/d1 0.480 / d1/d2 0.927 / var
ratio 0.495 / ARI boot 0.927, CIFAR-100 0.911 / 0.685 / 0.996 / 0.730 / 0.991; frozen Cars 0.800, CIFAR-100 0.892).

| setting | Cars ACC oracle K | Cars d0/d1 | Cars d1/d2 | Cars var ratio | Cars ARI boot | CIFAR ACC oracle K | CIFAR d0/d1 | CIFAR d1/d2 | CIFAR ARI boot |
|---|---|---|---|---|---|---|---|---|---|
| sub1_c01_f025 | 0.760 | 0.265 | 0.629 | 0.278 | 0.861 | 0.845 | 0.494 | 0.576 | 0.973 |
| sub1_c03_f025 | 0.682 | 0.355 | 0.477 | 0.369 | 0.796 | 0.656 | 0.671 | 0.413 | 0.855 |
| sub2_c01_f025 | 0.787 | 0.229 | 0.742 | 0.239 | 0.890 | 0.851 | 0.449 | 0.637 | 0.975 |
| sub2_c03_f025 | 0.714 | 0.304 | 0.553 | 0.316 | 0.831 | 0.835 | 0.528 | 0.527 | 0.938 |
| sub1_c01_f05 | 0.808 | 0.369 | 0.761 | 0.384 | 0.924 | 0.885 | 0.595 | 0.748 | 0.969 |
| sub1_c03_f05 | 0.743 | 0.460 | 0.600 | 0.476 | 0.844 | 0.837 | 0.677 | 0.619 | 0.917 |
| sub2_c01_f05 | 0.814 | 0.321 | 0.874 | 0.335 | 0.931 | 0.883 | 0.545 | 0.813 | 0.968 |
| sub2_c03_f05 | 0.773 | 0.389 | 0.669 | 0.404 | 0.880 | 0.878 | 0.608 | 0.687 | 0.967 |
| sub1_c01_f075 | 0.817 | 0.430 | 0.853 | 0.444 | 0.932 | 0.906 | 0.647 | 0.888 | 0.989 |
| sub1_c03_f075 | 0.779 | 0.521 | 0.687 | 0.536 | 0.879 | 0.886 | 0.709 | 0.735 | 0.961 |
| sub2_c01_f075 | 0.811 | 0.382 | 0.949 | 0.396 | 0.929 | 0.902 | 0.600 | 0.957 | 0.988 |
| sub2_c03_f075 | 0.797 | 0.449 | 0.753 | 0.464 | 0.904 | 0.900 | 0.654 | 0.788 | 0.980 |

Seed std of ACC oracle K <= 0.013 (Cars) and <= 0.015 (CIFAR-100).
- **No setting improves on var_floor 1.** Cars: the best settings (sub1_c01_f075 0.817, sub2_c01_f05 0.814) are within one seed std of
  0.810. CIFAR-100: every setting is below 0.911 (best 0.906), and all var_floor 0.25 / 0.5 settings are below frozen.
- **A lower var_floor trades R3 for R2 and R4.** d0/d1 falls (Cars 0.48 -> 0.23, CIFAR-100 0.69 -> 0.45): subclasses get tighter relative to their
  neighbours. But the within-subclass variation (var ratio) and ACC oracle K fall with it: the head squeezes images towards prototypes
  that are partly wrong.
- **lambda_coarse 0.3 is worse than 0.1 in every cell** (Cars -0.02 to -0.08, CIFAR-100 up to -0.19), less so at higher floors.
- **lambda_sub 2 helps only at low floors** (Cars f025 0.760 -> 0.787); at f075 it is level or lower but gives the best d1/d2 (0.95 on both datasets).
- Sensitivity only: these are test numbers, and the defaults (var_floor 1, lambda_sub 1, lambda_coarse 0.1) stay as they were.

## Prototype refresh vs EMA momentum (`configs/ksub_maskcon_new_refresh.yaml`; val, DINOv3-L, seeds 0-2)
Stanford Cars maskcon_new, batch 256, loss of `sub_var_coarse01`. Four arms, fixed in advance: `ema099` (EMA 0.99, no refresh: the original),
`refresh1` / `refresh5` (prototypes reset to a fresh k-means on z every 1 / 5 epochs, EMA 0.99 in between), `ema095` (EMA 0.95, no refresh:
can faster updates replace the refresh?). Per epoch and coarse class, the train ARI of the current assignments vs a fresh k-means on z,
measured before that epoch's refresh (`ksub_ari/<run>.csv`; Sedan and SUV are the classes that lose most at batch 256). The arm is chosen on
val subclass accuracy (ACC oracle K, ACC own; `split: val` / `eval_split: val`); test is not used. Conflicting images excluded (Cars 211).
```
CONFIG=configs/ksub_maskcon_new_refresh.yaml METHODS="frozen ema099" sbatch slurm/train_ksub.sh   # and METHODS=refresh1, refresh5, ema095
CONFIG=configs/eval_repr_ksub_maskcon_new_refresh_val.yaml sbatch slurm/eval_representation.sh
python scripts/summarize_ksub.py --config configs/ksub_maskcon_new_refresh.yaml
```

Results (val, slurm jobs 433583-433586 train, 437628 R1-R5; git `1862299-dirty`; per-epoch ARI in
`reports/ksub_maskcon_new_refresh_val/ari_per_epoch.csv`, summary `reports/ksub_maskcon_new_refresh_val/summary.md`). Mean ± std over seeds 0-2.

| | ACC oracle K | ACC own | ARI boot | kNN coarse | Sedan ACC oracle / own | SUV ACC oracle / own | train ARI vs fresh, epoch 100 (Sedan / SUV) |
|---|---|---|---|---|---|---|---|
| frozen | 0.810 | 0.818 ± 0.002 | 0.772 | 0.954 | 0.761 / 0.766 | 0.886 / 0.872 | - |
| ema099 | 0.683 ± 0.010 | 0.630 ± 0.011 | 0.668 ± 0.007 | 0.957 ± 0.002 | 0.496 / 0.363 | 0.528 / 0.452 | 0.38 / 0.43 |
| refresh1 | **0.816 ± 0.003** | **0.831 ± 0.006** | **0.779 ± 0.003** | 0.966 ± 0.005 | 0.748 / 0.772 | 0.868 / 0.884 | 0.99 / 0.97 |
| refresh5 | 0.767 ± 0.009 | 0.771 ± 0.002 | 0.725 ± 0.007 | 0.967 ± 0.002 | 0.633 / 0.693 | 0.707 / 0.767 | 0.57 / 0.72 |
| ema095 | 0.669 ± 0.017 | 0.602 ± 0.009 | 0.650 ± 0.011 | 0.962 ± 0.004 | 0.499 / 0.332 | 0.510 / 0.416 | 0.37 / 0.42 |

- **Refreshing every epoch is the val choice**; it is the only arm at or above frozen DINOv3-L (ACC oracle +0.006, ACC own +0.013). Sedan and SUV
  recover to about frozen (0.75 / 0.87 vs 0.76 / 0.89); the gain is in Cab, Convertible, Coupe. Refreshing every 5 epochs recovers about 2/3 of the gap.
- **Faster EMA does not replace the refresh:** EMA 0.95 is no better than 0.99 (ACC oracle 0.669 vs 0.683; ARI vs fresh k-means as low).
  Without a refresh the assignments drift away from a fresh k-means on z from epoch ~10 (Sedan ARI 0.82 at epoch 10 -> 0.38 at 100).
- **Agreement tracks accuracy:** over (arm, class) with K_c >= 13, Spearman rho between the final train ARI vs fresh k-means and val
  ACC oracle K / ACC own is 0.89 / 0.90 (0.94 / 0.93 on the five classes with K_c >= 18).
- In `refresh5` the ARI drops within the first epoch after a reset (Sedan 0.64 at cycle epoch 1, 0.60 at epoch 5): the drift is fast, so the
  refresh interval has to be short.
- Val is small (Sedan 205, SUV 149 images); differences between `refresh1` and frozen are within ~2 std.

## Soft-assignment temperature tau_a (`configs/ksub_maskcon_new_tau.yaml`; val, DINOv3-L, seeds 0-2)
On the val choice above (`refresh1`: batch 256, `sub_var_coarse01` loss, refresh every epoch, EMA 0.99), tau_a in {0.025, 0.05, 0.10}; tau,
loss weights, momentum, batch and epochs fixed. 0.025: sharper r (fewer blended neighbours, but wrong assignments are reinforced and fewer
positive pairs); 0.10: softer r (borderline images update prototypes, but subclasses overlap more). tau_a 0.05 reuses the `refresh1` runs
(identical training; R1-R5 re-scored in the new report dir, should match). Primary: val ACC oracle K; secondary: ACC own; paired per-seed
differences vs 0.05, per class for Sedan, SUV, Cab, Convertible, Coupe. Logged per epoch and class, before the refresh (an agreement measured after a reset
mostly reflects the reset): train ARI vs a fresh k-means on z and the mean assignment entropy H(r_i) / log K_c (not available for the
reused 0.05 runs). Conflicting images excluded (Cars 211).
```
CONFIG=configs/ksub_maskcon_new_tau.yaml METHODS=tau0025 sbatch slurm/train_ksub.sh   # and METHODS=tau010
CONFIG=configs/eval_repr_ksub_maskcon_new_tau_val.yaml sbatch slurm/eval_representation.sh
python scripts/summarize_ksub.py --config configs/ksub_maskcon_new_tau.yaml
```

Results (val; slurm jobs 438523 / 438527 train, 439522 R1-R5; git `1862299-dirty`; summary `reports/ksub_maskcon_new_tau_val/summary.md`,
per-epoch ARI / entropy `ari_per_epoch.csv` there). Re-scored tau_a 0.05 (`refresh1`) reproduces the earlier val numbers exactly.

| tau_a | ACC oracle K | ACC own | ARI boot | kNN coarse | paired diff vs 0.05, ACC oracle K (s0 / s1 / s2) | paired diff, ACC own |
|---|---|---|---|---|---|---|
| frozen | 0.810 | 0.818 ± 0.002 | 0.772 | 0.954 | | |
| 0.025 | **0.834 ± 0.013** | 0.824 ± 0.010 | **0.792 ± 0.005** | 0.962 ± 0.004 | +0.006 / +0.035 / +0.011 (mean +0.018) | -0.009 / +0.006 / -0.020 (-0.008) |
| 0.05 | 0.816 ± 0.003 | **0.831 ± 0.006** | 0.779 ± 0.003 | 0.966 ± 0.005 | | |
| 0.10 | 0.529 ± 0.009 | 0.527 ± 0.010 | 0.264 ± 0.010 | 0.930 ± 0.001 | -0.300 / -0.279 / -0.282 (-0.287) | -0.300 / -0.292 / -0.320 (-0.304) |

Per class, ACC oracle K / ACC own (mean over seeds): Sedan 0.748 / 0.772 (0.05) -> 0.780 / 0.795 (0.025); SUV 0.868 / 0.884 -> 0.875 / 0.886;
Cab 0.716 / 0.742 -> 0.756 / 0.751; Convertible 0.799 / 0.797 -> 0.805 / 0.759; Coupe 0.809 / 0.838 -> 0.840 / 0.801. ACC oracle K at 0.025 is
above 0.05 in 12 of 15 (class, seed) pairs (SUV s0 -0.074, Convertible s1 / s2 -0.024 / -0.008).
- **tau_a 0.10 collapses the subclass signal.** Assignment entropy / log K_c reaches 0.98 by epoch 5 and ~1.0 after: r is uniform over the
  K_c prototypes, L_sub stays at 3.3 (0.9 at 0.025), and the classes spread out (d0/d1 0.83, d1/d2 0.38). Pre-refresh ARI vs fresh k-means
  falls to 0.44-0.47 (mean of the five classes, epochs 20-80). Every class and seed loses 0.11-0.36 ACC oracle K.
- **tau_a 0.025 is the val choice on the primary metric**, but the margin is small: +0.018 ACC oracle K, positive on all three seeds (+0.006 to +0.035),
  while ACC own is -0.008 (two of three seeds negative); within ~1.5 std of 0.05. Assignments are almost hard (entropy / log K_c 0.01-0.02).
- **Sharper assignments stay closer to a fresh k-means before each refresh:** pre-refresh ARI over epochs 20-100 is higher at 0.025 in all five
  classes (Sedan 0.867 vs 0.832, Cab 0.953 vs 0.904; mean of five 0.926 vs 0.900 at epoch 60). Entropy at 0.05 was not logged (reused runs).

## Coarse-loss weight at tau_a 0.025 (`configs/ksub_maskcon_new_coarse.yaml`; val, DINOv3-L, seeds 0-2)
Can a weak L_coarse improve coarse separation without losing the gain from sharper assignments? lambda_coarse in {0, 0.03, 0.10} at tau_a 0.025,
refresh every epoch, EMA 0.99, lambda_sub 1, lambda_var 1 (var_floor 1), batch 256, tau 0.1, 100 epochs; nothing else changes. lambda_coarse 0.10
reuses the `tau0025` runs (identical; R1-R5 re-scored in the new report dir, should match). Primary: val ACC oracle K; alongside: R1 probe
coarse (linear probe) and kNN coarse, R3 (d0/d1, d1/d2), ACC own; paired per-seed differences vs 0.10; pre-refresh ARI and entropy logged as before.
Conflicting images excluded (Cars 211).
```
CONFIG=configs/ksub_maskcon_new_coarse.yaml METHODS=tau0025_c0 sbatch slurm/train_ksub.sh   # and METHODS=tau0025_c003
CONFIG=configs/eval_repr_ksub_maskcon_new_coarse_val.yaml sbatch slurm/eval_representation.sh
python scripts/summarize_ksub.py --config configs/ksub_maskcon_new_coarse.yaml
```

Choice rule, fixed before the val results: highest mean val ACC oracle K; if two arms are within one seed std of each other, the one with the
higher val probe coarse.

Results (val; slurm job 461649 R1-R5; git `2b82f53-dirty`; summary `reports/ksub_maskcon_new_coarse_val/summary.md`). Re-scored lambda_coarse 0.10
(`tau0025`) reproduces `reports/ksub_maskcon_new_tau_val/` exactly. Mean ± std over seeds 0-2.

| lambda_coarse | ACC oracle K | ACC own | NMI | ARI boot | probe coarse | kNN coarse | d0/d1 | d1/d2 | var ratio |
|---|---|---|---|---|---|---|---|---|---|
| frozen | 0.810 | 0.818 ± 0.002 | 0.910 | 0.772 | **0.974** | 0.954 | 0.409 | 0.880 | 0.421 |
| 0 (`tau0025_c0`) | **0.837 ± 0.011** | **0.837 ± 0.008** | **0.918** | **0.834 ± 0.005** | 0.341 ± 0.007 | 0.923 | 0.405 | 1.032 | 0.417 |
| 0.03 (`tau0025_c003`) | 0.831 ± 0.012 | 0.834 ± 0.006 | 0.916 | 0.824 ± 0.009 | 0.563 ± 0.019 | 0.953 | 0.429 | 1.023 | 0.442 |
| 0.10 (`tau0025`) | 0.834 ± 0.013 | 0.824 ± 0.010 | 0.914 | 0.792 ± 0.005 | 0.958 ± 0.003 | **0.962** | 0.480 | **0.940** | 0.491 |

- **The three arms tie on subclass accuracy:** ACC oracle K 0.831-0.837, all within one seed std (0.011-0.013) of each other; all are
  about +0.02-0.03 above frozen DINOv3-L.
- **By the rule, lambda_coarse 0.10 (`tau0025`) is the val choice:** among the tied arms it alone keeps the coarse structure (probe coarse 0.958 vs
  0.341 / 0.563; d1/d2 0.94 vs 1.03: without L_coarse the body types are no further apart than their subclasses).
- Dropping L_coarse gives slightly more stable clusters (ARI boot 0.834 vs 0.792) and ACC own (+0.013), not a higher ACC oracle K.

## Final Cars configuration on test (`configs/ksub_maskcon_new_final.yaml`; test, DINOv3-L, seeds 0-2)
The configuration chosen on val by the three sweeps above (refresh every epoch, tau_a 0.025, lambda_coarse from the coarse-loss sweep), scored once on test
against frozen DINOv3-L. No new training: the runs above already wrote their test embeddings. The val winner is lambda_coarse 0.10 (`tau0025`):
the final configuration is batch 256, k-means refresh every epoch, EMA 0.99, tau_a 0.025, lambda_coarse 0.1, lambda_sub 1, lambda_var 1 (var_floor 1).
The test reference for the earlier val choice (`refresh1`, tau_a 0.05) is `sub_var_coarse01` of `configs/ksub_maskcon_new_recluster.yaml` (same settings).
Conflicting images excluded (Cars 211).
```
CONFIG=configs/eval_repr_ksub_maskcon_new_final_test.yaml sbatch slurm/eval_representation.sh
python scripts/summarize_ksub.py --config configs/ksub_maskcon_new_final.yaml   # reports/ksub_maskcon_new_final/summary.md
```

Results (test; slurm job 463730; summary `reports/ksub_maskcon_new_final/summary.md`, per class `per_class.csv`). Mean ± std over seeds 0-2.

| | ACC oracle K | ACC own | NMI | ARI boot | kNN coarse | probe coarse | d0/d1 | d1/d2 | var ratio |
|---|---|---|---|---|---|---|---|---|---|
| frozen DINOv3-L | 0.800 | 0.792 ± 0.002 | 0.886 | 0.874 | 0.944 | **0.973** | 0.415 | 0.877 | 0.429 |
| earlier val choice (tau_a 0.05; `sub_var_coarse01` re-cluster) | 0.810 ± 0.008 | 0.811 | 0.886 | 0.927 | **0.978** | | 0.480 | 0.927 | 0.495 |
| **final (tau_a 0.025)** | **0.820 ± 0.009** | **0.813 ± 0.011** | **0.887** | **0.951** | 0.974 | 0.971 | 0.473 | 0.937 | 0.487 |

- **The val choice holds on test:** +0.020 ACC oracle K over frozen DINOv3-L (all three seeds above: 0.809 / 0.822 / 0.827) and +0.021 ACC own;
  clustering is much more stable (ARI boot 0.951 vs 0.874); coarse accuracy is kept (probe 0.971 vs 0.973, kNN +0.03).
- tau_a 0.025 adds +0.010 ACC oracle K and +0.024 ARI boot on test over tau_a 0.05, as on val (+0.018).
- Per class (ACC oracle K, frozen -> final): Cab 0.718 -> 0.787, Sedan 0.732 -> 0.778, SUV 0.821 -> 0.859, Coupe 0.767 -> 0.806, Van 0.683 -> 0.727,
  Wagon 0.846 -> 0.848; still below frozen: Hatchback 0.993 -> 0.960, Convertible 0.838 -> 0.792.
- NMI is level (0.887 vs 0.886) and the subclasses are less compact relative to each other (d0/d1 0.47 vs 0.42): the gain is in how the
  clusters are cut, not in tighter subclasses.

## Final configuration on the make scheme (`configs/ksub_make_final.yaml`; test, DINOv3-L, seeds 0-2)
Stanford Cars with coarse = 49 makes, hidden subclass = 189 make-models (K_c 1-22; 19 makes have K_c = 1). The final `maskcon_new` configuration
is carried over unchanged (tau_a 0.025, lambda_coarse 0.1, lambda_sub 1, lambda_var 1, k-means refresh every epoch, EMA 0.99). Batching is as
`configs/ksub_cars.yaml` (16 makes x 16 images = 256). Nothing was chosen on this scheme, and test is scored once. This supersedes the collapsed
first runs above. Slurm jobs 470780 (train) and 470781 (R1-R5, `configs/eval_repr_ksub_make_final.yaml`); git `da60077-dirty`; summary
`reports/ksub_make_final/summary.md`, per class `per_class.csv`. Conflicting images excluded: 154 (`make` list). Mean ± std over seeds. Clustering
columns are over the 30 makes with K_c >= 2. Baseline rows are from `reports/repr/summary.md` (DINOv3-B, seed 0).

| | kNN / probe make | Recall@1 | fine probe | ACC oracle K | NMI oracle K | ACC K-hat | ARI K-hat | d0/d1 | d1/d2 | var ratio | ARI boot | ACC own |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen DINOv3-L | 0.973 / **0.983** | **0.948** | **0.967** | 0.782 | 0.703 | 0.698 | 0.551 | **0.570** | **0.709** | **0.635** | 0.886 | 0.787 |
| **final (`tau0025`)** | **0.980** / 0.979 | 0.936 | 0.959 | **0.803 ± 0.004** | **0.710** | **0.789 ± 0.011** | **0.639** | 0.656 | 0.794 | 0.707 | **0.981 ± 0.001** | **0.801 ± 0.004** |
| first runs, `full` (collapsed) | 0.971 | | | 0.543 | 0.292 | | | 0.936 | 0.489 | 0.951 | 0.231 | 0.460 |
| GEORGE (DINOv3-B, best baseline) | 0.977 / 0.982 | 0.938 | 0.968 | 0.746 | 0.652 | 0.638 | 0.495 | 0.678 | 0.653 | 0.734 | 0.829 | |
| oracle: fine classifier | 0.901 / 0.860 | 0.922 | 0.929 | 0.928 | 0.827 | 0.849 | 0.764 | 0.526 | 0.824 | 0.601 | 0.921 | |

- **The `maskcon_new` configuration transfers without retuning:** +0.021 ACC oracle K over frozen DINOv3-L (seed std 0.004), the same gain as on
  `maskcon_new` (+0.020). It is the best non-oracle encoder on subclass clustering, but still 0.13 below the oracle.
- **Clustering becomes much more stable** (ARI boot 0.886 -> 0.981, above the oracle's 0.921). ACC K-hat rises 0.698 -> 0.789, but z was trained with
  K: only the K estimate on top of it is label-free.
- **As on `maskcon_new`, the subclasses do not get tighter.** d0/d1 0.570 -> 0.656 and var ratio 0.635 -> 0.707, and makes come closer relative to
  their models (d1/d2 0.709 -> 0.794). Recall@1 and the fine probe drop slightly (-0.012 / -0.008). The gain is in how the clusters are cut.
- Per make (ACC oracle K, frozen -> final): 10 of 30 rise by more than 0.01 (Acura 0.749 -> 0.962, Spyker 0.631 -> 0.837, Lamborghini +0.13,
  Suzuki and Bentley +0.11, Hyundai +0.08). 6 fall (HUMMER 0.963 -> 0.712, FIAT -0.07, Aston Martin -0.05, Dodge, Honda, Land Rover -0.01 to -0.02).
  The large swings are makes with 2-4 models and few test images.

## Unknown K: over-split training + re-estimated readout (`configs/ksub_{maskcon_new,cifar100}_oversplit.yaml`; val, DINOv3-L, seeds 0-2)
Follows from the plug-in K-hat result above. A wrong K fails in two separate ways. Under-estimating K during training merges subclasses in z (Cab,
aquatic_mammals, trees, small_mammals). Over-estimating it leaves z intact but ruins the final assignment (people K-hat 20: ACC own 0.29;
vehicles_1 12: 0.50 at ACC oracle K 0.98). So the K for training and the K for the readout are decoupled, and K_c is never read:
- **Training K** = ceil(k_over x K-hat), capped at the class's train size (`oversplit_k`). K-hat is estimated per seed on the frozen train features
  (`estimate_k`, k_max 60, as before). k_over in {1, 1.5, 2} (arms `a1`, `a15`, `a2`); k_over 1 is the plug-in K-hat with the new readout.
- **Readout**: after training, K-hat is re-estimated on the trained train z (`estimate_k`, `readout_k_max` 25 = R2's K_MAX), k-means with it
  on train z, and every image goes to its nearest centroid ("ACC own"). `frozen` = the same readout on f.
- Everything else is each dataset's own setting: Cars as the final configuration (refresh every epoch, tau_a 0.025, lambda_coarse 0.1); CIFAR-100
  as `configs/ksub_cifar100_khat.yaml` (refresh every epoch, tau_a 0.05, lambda_coarse 0.1). Batch 256 / 320.
- **Choice rule, fixed before any result:** highest mean val ACC own; if arms are within one seed std of each other, the smaller k_over. Test is
  scored once afterwards for the chosen arm, `a1` and `frozen`, against the plug-in K-hat runs, geosub and the known-K ksub.
Conflicting images excluded: Stanford Cars 211 (`maskcon_new` list), CIFAR-100 90. `repr_models/<run>.pt` stores both K (`k_train`, `k_c` = readout);
`scripts/summarize_ksub.py` reports both per class, and K err for the readout K.
```
CONFIG=configs/ksub_maskcon_new_oversplit.yaml METHODS="frozen a1" sbatch slurm/train_ksub.sh   # and METHODS=a15, METHODS=a2; cifar100 alike
CONFIG=configs/eval_repr_ksub_maskcon_new_oversplit_val.yaml sbatch slurm/eval_representation.sh
python scripts/summarize_ksub.py --config configs/ksub_maskcon_new_oversplit.yaml    # reports/ksub_maskcon_new_oversplit_val/summary.md
```
Results (val; training git `5a16be4-dirty` / `cebd55e-dirty`, R1-R5 and summary `c992ad8-dirty`; `reports/ksub_maskcon_new_oversplit_val/summary.md`,
`reports/cifar100/ksub_oversplit_val/summary.md`, per class `per_class.csv` there). Mean ± std over seeds 0-2. Conflicting images excluded
(Cars 211: 98 / 12 / 101 train / val / test; CIFAR-100 90: 68 / 5 / 17).

| | ACC own | ACC oracle K | ARI boot | kNN coarse | probe coarse | K err (readout) |
|---|---|---|---|---|---|---|
| Cars frozen | **0.687 ± 0.031** | 0.810 | 0.772 | 0.954 | 0.974 | 8.75 |
| Cars `a1` | 0.674 ± 0.025 | 0.799 ± 0.016 | 0.750 | 0.961 | 0.958 | 8.58 |
| Cars `a15` | 0.674 ± 0.044 | 0.810 ± 0.027 | 0.747 | 0.960 | 0.961 | 9.04 |
| Cars `a2` | 0.670 ± 0.020 | **0.821 ± 0.018** | 0.756 | 0.958 | 0.967 | 9.42 |
| CIFAR frozen | 0.725 ± 0.008 | 0.893 | 0.846 | 0.964 | 0.967 | 2.75 |
| CIFAR `a1` | **0.791 ± 0.010** | 0.854 ± 0.000 | 0.905 | 0.966 | 0.953 | 1.37 |
| CIFAR `a15` | 0.754 ± 0.015 | 0.888 ± 0.004 | 0.955 | 0.962 | 0.922 | 1.98 |
| CIFAR `a2` | 0.774 ± 0.007 | **0.900 ± 0.008** | 0.974 | 0.960 | 0.911 | 1.87 |

- **Choice rule: `a1` on both datasets.** Cars: the three arms are within one seed std (0.670-0.674), so the smallest k_over wins. CIFAR-100:
  `a1` is highest by more than one std (0.791 vs `a2` 0.774 ± 0.007). Over-splitting does not improve the final assignment.
- **Over-splitting protects z, as intended.** ACC oracle K rises with k_over on both datasets and `a2` is above frozen (Cars +0.011, CIFAR
  +0.007). The classes that `a1` merges recover: CIFAR aquatic_mammals 0.433 -> 0.761 (`a1` -> `a2`; frozen 0.907), trees 0.455 -> 0.677
  (0.755), small_mammals 0.573 -> 0.919 (0.712); Cars Cab 0.547 -> 0.649 (0.693).
- **The readout is now the bottleneck.** Re-estimating K on the trained z gives back too small a K in the classes that were under-estimated
  (aquatic_mammals and trees: 4 at `a2` vs K_c 5), and too large a K where K-hat was right, so ACC own falls there (CIFAR large_omnivores
  0.993 -> 0.671, reptiles 0.977 -> 0.720; Cars Wagon 0.833 -> 0.569).
- **On CIFAR-100 the re-estimated readout alone helps.** `a1` trains with the plug-in K-hat and only changes the readout. It halves the K error
  of frozen (1.37 vs 2.75) and fixes the classes where frozen over-estimates K (people K 14 -> 4: ACC own 0.363 -> 0.718; insects 0.576 ->
  0.912; household_furniture 0.481 -> 0.745; vehicles_1 0.532 -> 0.627). On Cars no trained arm beats frozen ACC own. There R2's readout cap of
  25 keeps Sedan (K_c 50) at K ≈ 24 and ACC own ≈ 0.48 in every arm, and K err stays at about 9.
- Val is not comparable with the plug-in K-hat table above (test), but val frozen ACC own (CIFAR 0.725) is close to test frozen (0.720).

Test, scored once for the val choice `a1` and `frozen` (`configs/eval_repr_ksub_{maskcon_new,cifar100}_oversplit_test.yaml`, R1-R5 and summary at
git `7d92fbc`; training runs as on val; summaries `reports/ksub_maskcon_new_oversplit_test/summary.md`,
`reports/cifar100/ksub_oversplit_test/summary.md`, per class `per_class.csv` there). Mean ± std over seeds 0-2. Reference rows on test: plug-in K-hat
(`sub_var_coarse01` of the table above: K-hat with k_max 60 for training and final assignment), known-K ksub (Cars: final configuration; CIFAR-100:
`sub_var_coarse01` re-cluster), geosub `geo_sub` (L) (`reports/repr_maskcon_new/summary.md`; not run on CIFAR-100). ACC K-hat = R2's own label-free
k-means on z (K-hat cap 25). Conflicting images excluded (Cars 211, CIFAR-100 90).

| | ACC own | ACC K-hat (R2) | ACC oracle K | NMI oracle K | Recall@1 / fine probe | d0/d1 | d1/d2 | var ratio | ARI boot | kNN / probe coarse | K err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Cars frozen DINOv3-L (readout cap 25) | 0.659 ± 0.034 | 0.660 | **0.800** | 0.886 | **0.935 / 0.950** | **0.415** | 0.877 | **0.429** | 0.874 | 0.944 / **0.973** | 8.75 |
| Cars `a1` | 0.657 ± 0.029 | 0.667 ± 0.018 | 0.773 ± 0.026 | 0.865 | 0.926 / 0.945 | 0.479 | 0.921 | 0.492 | 0.877 | **0.976** / 0.972 | 8.58 |
| Cars plug-in K-hat (cap 60) | 0.721 ± 0.023 | | 0.767 ± 0.024 | 0.862 | | 0.488 | 0.912 | 0.502 | 0.861 | 0.978 / | 5.42 |
| Cars geosub `geo_sub` (L) | 0.713 (prototypes) | **0.724** | 0.795 | **0.889** | 0.934 / 0.949 | 0.402 | | 0.416 | **0.896** | 0.947 / | |
| Cars known-K ksub (uses K) | 0.813 | | 0.820 | 0.887 | | 0.473 | 0.937 | 0.487 | 0.951 | 0.974 / 0.971 | 0 |
| CIFAR frozen DINOv3-L (readout cap 25) | 0.725 ± 0.007 | 0.778 | **0.892** | **0.800** | **0.923 / 0.961** | 0.733 | **0.921** | 0.773 | 0.891 | 0.964 / **0.966** | 2.75 |
| CIFAR `a1` | **0.789 ± 0.009** | **0.829 ± 0.001** | 0.853 ± 0.001 | 0.782 | 0.917 / 0.944 | **0.689** | 0.959 | **0.734** | **0.914** | **0.965** / 0.949 | **1.37** |
| CIFAR plug-in K-hat (cap 60) | 0.725 ± 0.004 | | 0.850 ± 0.004 | 0.781 | | 0.688 | 0.956 | 0.732 | 0.912 | 0.965 / | 3.05 |
| CIFAR known-K ksub (uses K) | 0.911 | | 0.911 | | | 0.685 | 0.996 | 0.730 | 0.991 | 0.968 / | 0 |

- **CIFAR-100: the val result holds on test.** `a1` is the best label-free row: ACC own +0.064 over frozen DINOv3-L (0.789 vs 0.725) and over the
  plug-in K-hat run, ACC K-hat +0.051 (0.829 vs 0.778), K err halved (1.37 vs 2.75), and stabler, slightly tighter subclasses (ARI boot 0.914, var ratio
  0.734). The gain is in the classes where K-hat on f over-estimates: people (K 14 -> 4) ACC own 0.348 -> 0.702, insects (12.7 -> 5.7) 0.585 -> 0.917,
  household_furniture (14.3 -> 7.3) 0.457 -> 0.731, vehicles_1 (12.3 -> 9.3) 0.515 -> 0.607.
- **CIFAR-100: under-estimated classes still merge.** ACC oracle K is -0.039 below frozen, all in the classes trained with too few prototypes
  (aquatic_mammals and trees K 2, small_mammals 3, vs K_c 5): 0.830 -> 0.420, 0.603 -> 0.450, 0.844 -> 0.596. The re-estimated readout cannot split
  them again. Still 0.12 below the known-K ksub.
- **Stanford Cars: no gain.** `a1` is level with frozen DINOv3-L on ACC own (0.657 vs 0.659) and ACC K-hat (0.667 vs 0.660), and -0.027 on ACC
  oracle K (Cab K 6.7 vs K_c 18: 0.718 -> 0.528). Both are below the plug-in K-hat run (ACC own 0.721) and geosub (0.713 / 0.724): the readout cap of
  25 leaves Sedan (K_c 50) at K ≈ 24 (ACC own 0.47) and SUV / Convertible / Coupe at the cap, so K err rises from 5.4 (cap 60) to 8.6. The cap,
  not the trained head, sets the Cars result.
- **Summary: estimating K costs most of the known-K gain.** Best label-free ACC own vs known-K ksub: CIFAR-100 0.789 vs 0.911, Cars 0.721 (plug-in) vs
  0.813. Training K should err high (over-splitting protects z, val above), and the readout needs an estimator whose range covers the
  largest K_c; neither is chosen here on test.

## K estimators (`configs/kest_{maskcon_new,cifar100}.yaml`; val, frozen DINOv3-L, seeds 0-2)
Follows from the over-split test result: training K and readout K both come from the silhouette K-hat on the class's PCA-50, which
under-estimates (Cab, aquatic_mammals, trees, small_mammals) and, with R2's cap of 25, cannot reach Sedan's K_c of 50. Before retraining,
label-free estimators are compared on the frozen features alone (`scripts/compare_k_estimators.py`, no training). Per estimator, seed and coarse
class: K-hat on the frozen train features (`estimate_k`, coarse labels only), then ksub's frozen readout (k-means with K-hat on train f, each val
image to its nearest centroid). Estimators, all fixed in advance, k_max 60 unless stated:
- `sil_pca50_k25`: the current readout (silhouette, PCA-50, k_max 25); reproduces the val frozen ACC own of the over-split runs (Cars 0.687, CIFAR-100 0.725).
- `sil_pca50`: the current training K-hat (plug-in).
- `sil_full`: silhouette on the full L2-normalised features instead of PCA-50.
- `sil_up`: the largest K whose silhouette is >= 0.9 x the best (`select_k(tol=0.1)`): biased upwards, since under-estimating K is the costlier error.
- `stability`: normalised subsample stability (Lange et al. 2004, `stability_k`): per K, k-means on two disjoint halves, the second half labelled by
  its own clustering and by the first half's nearest centroid; instability = 1 - Hungarian agreement of the two, averaged over 10 splits and divided
  by the same quantity for two random K-labellings. Argmin over K.
- `eigengap`: the largest eigengap of the diffusion-map spectrum on the kNN graph of the PCA-50 (`eigengap_k`, R2's diffusion K-hat).

Scored with the true K_c and the val fine labels (evaluation only): K err = mean |K-hat - K_c|, under = share of classes with K-hat < K_c, bias =
mean K-hat - K_c, val ACC own. **Choice rule, fixed before any result, per dataset:** lowest mean K err; estimators within one seed std of the
lowest -> the lower under share; then the higher val ACC own. The winner becomes ksub's estimator for training and readout in the next step. Test is
not used. Conflicting images excluded (Cars 211, CIFAR-100 90).
```
CONFIG=configs/kest_maskcon_new.yaml sbatch slurm/compare_k_estimators.sh    # and configs/kest_cifar100.yaml
```
Results (1 Dec 2026; val; git `be67263`-dirty; `reports/kest_maskcon_new_val/summary.md`, `reports/cifar100/kest_val/summary.md`, per class
`per_class.csv` there). Mean ± std over seeds of means over classes with K_c >= 2. Conflicting images excluded (Cars 211, CIFAR-100 90).

| estimator | Cars K err | Cars under | Cars bias | Cars ACC own | CIFAR K err | CIFAR under | CIFAR bias | CIFAR ACC own |
|---|---|---|---|---|---|---|---|---|
| `sil_pca50_k25` (current readout) | 8.75 ± 0.70 | 0.875 | -6.75 | 0.687 ± 0.031 | 2.75 ± 0.27 | 0.20 | +1.85 | 0.725 ± 0.008 |
| `sil_pca50` | 5.50 ± 0.33 | **0.500** | +0.67 | **0.748 ± 0.034** | 3.05 ± 0.10 | 0.20 | +2.15 | 0.721 ± 0.007 |
| `sil_full` | **5.33 ± 0.26** | 0.667 | -3.00 | 0.731 ± 0.011 | 4.80 ± 0.67 | 0.15 | +4.00 | 0.700 ± 0.013 |
| `sil_up` | 11.67 ± 0.29 | 0.083 | +11.50 | 0.734 ± 0.004 | 5.93 ± 0.93 | 0.10 | +5.40 | 0.623 ± 0.020 |
| `stability` | 14.83 ± 1.42 | 0.792 | -14.42 | 0.463 ± 0.022 | **0.85 ± 0.05** | 0.38 | -0.75 | **0.792 ± 0.014** |
| `eigengap` | 7.46 ± 1.16 | 0.125 | +6.71 | 0.745 ± 0.012 | 12.38 ± 1.17 | 0.10 | +11.85 | 0.508 ± 0.003 |

- **Choice by the fixed rule: Cars `sil_pca50` (k_max 60), CIFAR-100 `stability`.** Cars: `sil_full` has the lowest K err, `sil_pca50` is within one
  seed std (5.50 vs 5.33 ± 0.26) with the lower under share (0.50 vs 0.67). CIFAR-100: `stability` is lowest by far.
- **Cars: the cap of 25 was the main loss.** `sil_pca50` vs the current readout is +0.061 val ACC own, almost all from Sedan (K-hat 23 -> 47, K_c 50:
  ACC own 0.48 -> 0.74). **CIFAR-100: stability fixes the over-estimates** (people 14 -> 3.7, household_furniture 14.3 -> 4.7, insects 12.7 -> 5),
  +0.067 val ACC own.
- **No estimator works on both.** Stability collapses on Cars (Sedan 2, Coupe 2.3: ACC own 0.463); eigengap over-estimates on CIFAR-100 (12.4 K err).
  The rule picks per dataset, as fixed in advance; a single label-free estimator is not established.

## Split-test K estimators (`configs/kest_split_*.yaml`; val, frozen DINOv3-L, seeds 0-2; spec 8 Dec 2026, before any result)
Follows from the K-estimator comparison above: no estimator works on every dataset, and estimating K costs most of the known-K gain (the failure
analysis: under-split near-twin subclasses). Idea from single-cell sub-clustering: split a cluster only when there is evidence of two groups,
instead of scoring every K globally. `split_k` (`lsgen/eval/representation.py`) bisects each coarse class recursively on its PCA-50: 2-means is
fitted on a random half of the cluster, the other half is projected on the axis joining the two centres, and the cluster is kept split if that
projection shows two groups and both parts have >= 10 points; it stops when nothing splits or at k_max 60. Fitting the axis and testing on the same
points splits even a single Gaussian ("double dipping"; checked on synthetic data, `tests/test_representation.py`), so the test always uses held-out
points. Arms, all fixed in advance, next to the two current choices (`sil_pca50`, the Cars choice; `stability`, the CIFAR-100 choice):
- `split_ad`: G-means' Anderson-Darling normality test at alpha 1e-4 (Hamerly & Elkan 2003, corrected A*^2 > 1.8692).
- `split_ad_n500`: the same on at most 500 held-out points, so the test's power does not grow with the class size (BREEDS classes are 40x Cars').
- `split_bic`: a two-component 1-D Gaussian mixture has a lower BIC than one Gaussian.

Datasets: Cars `maskcon_new` and `make`, CIFAR-100, BREEDS Living-17 and Entity-30 (frozen features only; the BREEDS ksub milestones in
docs/EXPERIMENT_BREEDS.md are separate). Scored as above: K err, under, bias, val ACC own of ksub's frozen readout (k-means with K-hat on train f,
val images to the nearest centroid). Test is not used. Conflicting images excluded on every dataset (counts in each summary).
**Rules, fixed before any result.** (1) Per dataset, the rule above (lowest mean K err; within one seed std -> lower under share; then higher
val ACC own). (2) One estimator for all: a split arm replaces the per-dataset choices if on every dataset its mean val ACC own is at least the
better reference's (`sil_pca50`, `stability`) minus one seed std of that reference; if several qualify, the highest mean ACC own over datasets.
A qualifying arm then becomes ksub's K estimator for the unknown-K runs (training and readout) on all benchmarks.
```
for d in maskcon_new make cifar100 breeds_living17; do CONFIG=configs/kest_split_$d.yaml sbatch slurm/compare_k_estimators.sh; done
CONFIG=configs/kest_split_breeds_entity30.yaml sbatch --mem=128G --time=24:00:00 slurm/compare_k_estimators.sh   # ~290k train images
```
Results (8 Dec 2026; val; git `285a58f`-dirty; `reports/kest_split_maskcon_new_val/`, `reports/kest_split_make_val/`,
`reports/{cifar100,breeds_living17,breeds_entity30}/kest_split_val/`). K err / val ACC own, mean ± std over seeds 0-2, macro over coarse classes
with K_c >= 2. Conflicting images excluded on every dataset (counts in each summary).

| | Cars maskcon_new | Cars make | CIFAR-100 | Living-17 | Entity-30 |
|---|---|---|---|---|---|
| sil_pca50 | 5.50 / 0.748 ± 0.034 | 2.08 / 0.727 ± 0.003 | 3.05 / 0.721 ± 0.007 | 1.96 / **0.778 ± 0.009** | 1.56 / 0.855 ± 0.008 |
| stability | 14.83 / 0.463 ± 0.022 | 2.49 / 0.644 ± 0.026 | **0.85 / 0.792 ± 0.014** | **1.00** / 0.746 ± 0.038 | **0.93** / 0.850 ± 0.016 |
| split_ad | **1.67 / 0.806 ± 0.008** | **0.91 / 0.759 ± 0.003** | 9.90 / 0.485 ± 0.011 | 22.18 / 0.283 ± 0.009 | 46.80 / 0.264 ± 0.002 |
| split_ad_n500 | 2.25 / 0.798 ± 0.002 | 0.91 / 0.759 ± 0.003 | 10.10 / 0.483 ± 0.006 | 21.88 / 0.279 ± 0.009 | 47.83 / 0.261 ± 0.002 |
| split_bic | 3.88 / 0.803 ± 0.006 | 1.22 / 0.764 ± 0.007 | 18.13 / 0.352 ± 0.013 | 36.82 / 0.200 ± 0.004 | 51.94 / 0.246 ± 0.001 |

- **Rule 2 fails:** no split arm comes near the references on CIFAR-100 or BREEDS, so there is no single estimator for all benchmarks.
- **Rule 1 (per dataset):** Cars maskcon_new -> `split_ad` (K err 5.50 -> 1.67, val ACC own +0.058 over `sil_pca50`); Cars make -> `split_ad`
  (2.08 -> 0.91, +0.032); CIFAR-100 -> `stability` (unchanged); Living-17 -> `stability` (lowest K err, though `sil_pca50` has the higher
  ACC own); Entity-30 -> `stability` (0.93 vs 1.56; ACC own tied within one std).
- **Reading:** where subclasses have few images (Cars, ~40 per make-model / body type split over many models), a split needs real evidence and
  K comes out close to the label count. With hundreds of images per subclass (CIFAR-100 ~400, ImageNet ~1,000) the test finds real
  structure *inside* labelled subclasses and over-splits, on BREEDS up to the k_max of 60. Capping the test at 500 points does not help, so it is not
  only the test's power growing with n: DINOv3 sees non-Gaussian structure below the labelled level. A significance test answers "is there
  any structure?", not "is it at the labels' granularity?"; an effect-size criterion (e.g. Ashman's D) would be the next arm, fixed in advance.

## Unknown K on the make scheme (`configs/ksub_make_oversplit.yaml`; test, DINOv3-L, seeds 0-2)
The `a1` arm above (the val choice on `maskcon_new` and CIFAR-100) carried over unchanged to the make scheme (coarse = 49 makes, subclass = 189
make-models, K_c 1-22), with the make-scheme batching of `configs/ksub_make_final.yaml` (16 makes x 16 images). Nothing is chosen on this scheme;
test is scored once against `frozen` (same readout on f) and the known-K run (`reports/ksub_make_final/`: ACC oracle K 0.803, ACC own 0.801).
The readout cap of 25 lies above every K_c here, so this also checks the Cars result without the Sedan cap. Conflicting images excluded (make
scheme: 154).
```
CONFIG=configs/ksub_make_oversplit.yaml sbatch slurm/train_ksub.sh
CONFIG=configs/eval_repr_ksub_make_oversplit.yaml sbatch slurm/eval_representation.sh
python scripts/summarize_ksub.py --config configs/ksub_make_oversplit.yaml    # reports/ksub_make_oversplit/summary.md
```
Results (3 Dec 2026; test; training git `12b2a23`-dirty, R1-R5 and summary `be67263`-dirty; `reports/ksub_make_oversplit/summary.md`, per make
`per_class.csv`). Mean ± std over seeds 0-2, macro over makes with K_c >= 2. Conflicting images excluded (make scheme: 154).

| | ACC own | ACC K-hat (R2) | ACC oracle K | NMI oracle K | d0/d1 | var ratio | ARI boot | kNN / probe coarse | K err |
|---|---|---|---|---|---|---|---|---|---|
| frozen DINOv3-L | 0.706 ± 0.004 | 0.698 | **0.782** | **0.703** | **0.570** | **0.635** | **0.886** | **0.973 / 0.983** | 1.95 |
| `a1` | **0.709 ± 0.002** | **0.710 ± 0.007** | 0.760 ± 0.005 | 0.653 | 0.671 | 0.723 | 0.827 | 0.971 / 0.979 | **1.74** |
| known-K ksub (`ksub_make_final`, uses K) | 0.801 | | 0.803 | | | | | | 0 |

- **No gain, as on Cars `maskcon_new`, now without the readout cap binding:** `a1` is level with frozen on ACC own (+0.003) and ACC K-hat
  (+0.012), and below it on ACC oracle K (-0.022), NMI and cluster stability (ARI boot 0.827 vs 0.886).
- **The loss is K, not z:** ACC own is 0.09 below the known-K run. Silhouette K-hat collapses to 2 in several makes (Audi K_c 13: ACC own 0.22;
  Acura 6: 0.37; Aston Martin 4: 0.30), for both frozen and `a1`; re-estimating K on z lowers K err only slightly (1.95 -> 1.74).
- With the K-estimator result above, the unknown-K ksub gains only where frozen K-hat over-estimates (CIFAR-100); on both Cars schemes the
  estimator, not the trained head, is what limits ACC own.

## Unknown K with the chosen K estimator (`configs/ksub_{maskcon_new,cifar100}_kest_test.yaml`; test, DINOv3-L, seeds 0-2)
The val-chosen estimators above replace the silhouette K-hat in both places it is used, training K and readout K (`k_estimator`, the
`estimate_k` arguments): Cars `maskcon_new` `sil_pca50` with the readout cap raised from 25 to 60, CIFAR-100 `stability` (k_max 60 for both).
Everything else is the over-split test configuration (`a1`, k_over 1, and frozen). Nothing is chosen here, so it runs once, on test.
Conflicting images excluded (Cars 211, CIFAR-100 90).
```
CONFIG=configs/ksub_maskcon_new_kest_test.yaml sbatch slurm/train_ksub.sh                   # and configs/ksub_cifar100_kest_test.yaml
CONFIG=configs/eval_repr_ksub_maskcon_new_kest_test.yaml sbatch slurm/eval_representation.sh # after training; and ..._cifar100_kest_test.yaml
python scripts/summarize_ksub.py --config configs/ksub_maskcon_new_kest_test.yaml           # reports/ksub_maskcon_new_kest_test/summary.md
python scripts/summarize_ksub.py --config configs/ksub_cifar100_kest_test.yaml              # reports/cifar100/ksub_kest_test/summary.md
```
**Analysis, fixed before any result.** Primary metric ACC own; secondary ACC oracle K (z quality with K fixed) and K err. A difference counts if
it exceeds twice the larger seed std of the two runs compared. (1) Does the estimator help? Each method against itself in the over-split test
table above (Cars frozen 0.659 ± 0.034, `a1` 0.657 ± 0.029; CIFAR-100 frozen 0.725 ± 0.007, `a1` 0.789 ± 0.009). Expected from val: about
+0.06 for frozen on both. (2) Does training help, once K is better? `a1` against frozen with the new estimator. R2's "ACC K-hat" column keeps
its own fixed estimator (silhouette, k_max 25): it is an evaluation protocol, not ksub's readout.

Results (6 Dec 2026; test; training, R1-R5 and summary git `be67263`-dirty; `reports/ksub_maskcon_new_kest_test/summary.md`,
`reports/cifar100/ksub_kest_test/summary.md`, per class `per_class.csv` there). Mean ± std over seeds 0-2, macro over classes. Conflicting images
excluded (Cars 211, CIFAR-100 90). "old" = the over-split test runs above (silhouette K-hat, readout cap 25).

| | ACC own | old ACC own | ACC oracle K | NMI oracle K | var ratio | ARI boot | kNN / probe coarse | K err (readout) |
|---|---|---|---|---|---|---|---|---|
| Cars frozen (`sil_pca50`, k_max 60) | **0.719 ± 0.034** | 0.659 ± 0.034 | **0.800** | **0.886** | **0.429** | 0.874 | 0.944 / **0.973** | **5.42** |
| Cars `a1` | 0.715 ± 0.032 | 0.657 ± 0.029 | 0.774 ± 0.017 | 0.863 | 0.492 | 0.873 | **0.976** / 0.970 | 5.58 ± 1.38 |
| CIFAR frozen (`stability`) | 0.791 ± 0.015 | 0.725 ± 0.007 | **0.892** | **0.800** | 0.773 | **0.891** | 0.964 / **0.966** | 0.85 |
| CIFAR `a1` | **0.796 ± 0.011** | 0.789 ± 0.009 | 0.809 ± 0.012 | 0.751 | **0.753** | 0.880 | **0.968** / 0.945 | 0.85 |

- **(1) The estimator lifts frozen by about the val amount on both datasets: +0.060 Cars, +0.066 CIFAR-100.** On CIFAR-100 that passes the rule
  (bar 0.030). On Cars it falls just short (bar 0.068): the Cars seed std is 0.034, so 3 seeds can't resolve +0.06 there. `a1` gains +0.058 on
  Cars (bar 0.064, not resolved) and +0.007 on CIFAR-100 (bar 0.022, none): the new estimator gives frozen what over-split training used to give `a1`.
- **(2) Once K is better, training adds nothing to ACC own:** `a1` vs frozen -0.004 on Cars, +0.005 on CIFAR-100 (bars 0.068 and 0.030).
- **Training with an under-estimated K damages z.** ACC oracle K for `a1` is below frozen on both (Cars -0.026, within the bar of 0.034; CIFAR-100
  -0.083, beyond the bar of 0.024, and -0.044 below the old `a1`). The loss is in the classes where K-hat is far too low: CIFAR-100 aquatic_mammals
  (K-hat 2, K_c 5) 0.83 -> 0.42, food_containers (2.3) 0.85 -> 0.50, small_mammals (2.7) 0.84 -> 0.54, non-insect_invertebrates (3.7) 0.89 -> 0.68;
  Cars Cab (6.7, K_c 18) 0.72 -> 0.51. Stability's lower K-hat on CIFAR-100 (K err 0.85, but biased low) is what turns this on, in line with
  "training K should err high" above.
- **On Cars the readout re-estimate on z under-shoots:** `a1` readout K on Sedan is 33 against 47 on f (K_c 50): ACC own 0.613 vs 0.723 frozen.
  Coupe, Hatchback and Van gain under `a1` and offset it.
- What is left is K under-estimation in a few classes that no estimator recovers (Cab, aquatic_mammals, trees, small_mammals, food_containers;
  ACC own 0.36-0.52). The known-K ceiling stays at 0.813 / 0.911.

## Over-split and merge (`configs/ksub_{maskcon_new,cifar100}_merge.yaml`; val, DINOv3-L, seeds 0-2)
Follows from the result above: the unknown-K loss is K, mostly under-estimates (Cab, aquatic_mammals, food_containers, small_mammals, trees:
K-hat 2-7), which training then locks in, and the re-estimated readout shrinks K further (Sedan 47 -> 33). Two ways to let training err high,
on top of the val-chosen K estimators (`k_estimator` as in the test configs above):
- `a2`: train with 2 x K-hat prototypes (`k_over: 2`, existing code), readout K re-estimated on the trained z as before.
- `m2`: train with 2 x K-hat prototypes, then merge (`readout: merge`, `merge_prototypes`): per class, train images go to their nearest trained
  prototype, and the closest pair of clusters (centroid distance on the class's PCA-50 of z) is merged while the silhouette of the pair's own
  split is below SIL_MIN = 0.10 (R2's existing "no evidence of more than one cluster" level, not tuned), until every pair passes. The data
  decides the final K, which can end above K-hat.
- `frozen_m2`: the same merge on k-means with 2 x K-hat on the frozen features (no training): whether a gain comes from training or from the merge.
- `frozen`, `a1`: references (the test configuration above, now on val).
**Choice, fixed before any result:** highest mean val ACC own; arms within one seed std of it -> the simpler (a1 < a2 < m2). The chosen trained arm
and frozen are then scored once on test. Conflicting images excluded (Cars 211, CIFAR-100 90).
```
CONFIG=configs/ksub_maskcon_new_merge.yaml METHODS="frozen frozen_m2 a1" sbatch slurm/train_ksub.sh   # and METHODS=a2, METHODS=m2; cifar100 alike
CONFIG=configs/eval_repr_ksub_maskcon_new_merge_val.yaml sbatch slurm/eval_representation.sh          # after the three training jobs
python scripts/summarize_ksub.py --config configs/ksub_maskcon_new_merge.yaml                         # reports/ksub_maskcon_new_merge_val/summary.md
```

**Results (val, 7 Dec; `reports/ksub_maskcon_new_merge_val/`, `reports/cifar100/ksub_merge_val/`; mean ± seed std):**

| arm | Cars ACC own | Cars K err | Cars ACC oracle K | CIFAR ACC own | CIFAR K err | CIFAR ACC oracle K |
|---|---|---|---|---|---|---|
| frozen | 0.749 ± 0.033 | 5.4 | 0.810 | 0.792 ± 0.014 | 0.85 | 0.893 |
| frozen_m2 | 0.666 ± 0.010 | 26.4 | 0.810 | 0.657 ± 0.007 | 3.90 | 0.893 |
| a1 | 0.733 ± 0.033 | 6.0 | 0.797 | 0.800 ± 0.012 | 0.83 | 0.815 |
| a2 | 0.714 ± 0.021 | 7.4 | 0.813 | 0.816 ± 0.054 | 1.15 | 0.898 |
| m2 | 0.669 ± 0.011 | 23.8 | 0.816 | 0.702 ± 0.010 | 2.92 | 0.893 |

- **Choice by the fixed rule: a1 on both** (Cars: a1 highest trained arm; CIFAR: a2 highest, a1 within one seed std of it (0.054) -> simpler).
- **The merge does not merge**: the split test at SIL_MIN 0.10 keeps almost every over-split cluster (Sedan 87-100 for K_c 50, Coupe ~71 for
  29); frozen_m2 alike, so the rule, not training, fails. SIL_MIN is not re-tuned on these results.
- **Training with 2 x K-hat (a2) mends the embedding where K-hat is too small**: CIFAR ACC oracle K 0.898 vs a1 0.815, ARI boot 0.96 vs 0.86;
  ACC own aquatic_mammals 0.40 -> 0.76, food_containers 0.46 -> 0.81, small_mammals 0.53 -> 0.82, trees 0.40 -> 0.68, Cars Cab 0.37 -> 0.54.
  But the readout re-estimated on the trained z now over-shoots where K-hat was right (fish 0.93 -> 0.77, vehicles_2 0.96 -> 0.78, household
  electrical devices K 8; Cars Wagon K 10 for 6, 0.85 -> 0.57; Hatchback K 34 for 14), and seeds disagree (CIFAR 0.814 / 0.872 / 0.763).
- Diagnosis: over-split training helps the representation; the final-K step (re-estimate or merge) throws it away.

**Follow-up arm `a2f` (added after the results above, so it is not a pre-registered choice):** a2's training with the frozen-feature K-hat kept
for the readout (`readout: frozen`). Expected before running: it removes a2's over-shoot but keeps K-hat ~2 where it was under-estimated, which
caps ACC own there near 0.4-0.5, so roughly frozen's level overall. It goes to test only if its mean val ACC own beats a1 and frozen by more than
one seed std. Conflicting images excluded (Cars 211, CIFAR-100 90).
```
CONFIG=configs/ksub_maskcon_new_merge.yaml METHODS=a2f sbatch slurm/train_ksub.sh   # cifar100 alike; then the eval configs above (now with a2f)
```

**a2f result (val, 7 Dec):** ACC own Cars 0.743 ± 0.040 (frozen 0.749 ± 0.033, a1 0.733), CIFAR-100 0.793 ± 0.017 (frozen 0.792 ± 0.014, a1
0.800): level with frozen, as expected, so it does not go to test. Per class it removes a2's over-shoot (fish 0.91, vehicles_2 0.96; Cars Sedan
0.79, best of all arms) but keeps K-hat's under-estimates (aquatic_mammals 0.40, trees 0.39, Cab 0.35). The embedding itself is no worse than
frozen any more: ACC oracle K 0.817 / 0.894 (frozen 0.810 / 0.893, a1 0.797 / 0.815), ARI boot on CIFAR 0.96 (frozen 0.85). Over-split
training is harmless to the representation; ACC own with unknown K is limited by the K estimate on frozen features, not by training.

## a2f on test (`configs/ksub_{cifar100,maskcon_new}_a2f_test.yaml`, `configs/ksub_make_a2f.yaml`; test, DINOv3-L, seeds 0-2)
Follows from the a2f val result above. ACC own with unknown K is limited by the K estimate on the frozen features, but the over-split embedding
itself is better than frozen on val CIFAR-100 on R1-R5: R2 ACC K-hat 0.872 ± 0.009 vs 0.679, R5 ARI boot 0.959 vs 0.846, R4 var ratio 0.735 vs
0.773. On val Cars `maskcon_new` it is level (R2 ACC K-hat 0.691 vs 0.686) and better only on kNN coarse. a2f was added after the val results and
failed its own go-to-test rule (on ACC own); it goes to test now on a different criterion, chosen after seeing val. Test is scored once, and nothing is chosen on it.
- CIFAR-100 and Cars `maskcon_new`: the a2f and frozen runs of `configs/ksub_{cifar100,maskcon_new}_merge.yaml`, unchanged. They already wrote their
  test embeddings, so there is no new training.
- Stanford Cars make scheme (49 makes / 189 make-models): a2f carried over unchanged (k_over 2, `readout: frozen`, Cars' val-chosen estimator
  `sil_pca50`, k_max 60), with the batching of `configs/ksub_make_oversplit.yaml`. Nothing is chosen on this scheme.

**Analysis, fixed before any test result.** Primary metric: R2 ACC K-hat, R2's own label-free k-means on z (silhouette, k_max 25, the same for
every encoder; not ksub's readout). Secondary: R5 ARI boot and R4 var ratio. Reported alongside: R2 ACC / NMI oracle K, NMI K-hat, Recall@1 /
fine probe, R3 d0/d1 and d1/d2, R1 kNN / probe coarse, ACC own and K err. a2f is compared with frozen DINOv3-L on each dataset. A difference counts if it exceeds twice the
larger seed std of the two (frozen's R1-R5 have no seed std, so the bar is 2 × a2f's std). Expected from val: a clear R2 ACC K-hat and R5 gain on CIFAR-100, none
on either Cars scheme. Each dataset is reported as it comes out, with no per-dataset changes afterwards. Reference rows: a1 on test
(`reports/cifar100/ksub_kest_test/`, `reports/ksub_maskcon_new_kest_test/`, `reports/ksub_make_oversplit/`) and the known-K ksub.
Conflicting images excluded (Cars `maskcon_new` 211, make scheme 154, CIFAR-100 90).
```
CONFIG=configs/eval_repr_ksub_cifar100_a2f_test.yaml sbatch slurm/eval_representation.sh       # and ..._maskcon_new_a2f_test.yaml
CONFIG=configs/ksub_make_a2f.yaml sbatch slurm/train_ksub.sh                                   # make scheme only; then:
CONFIG=configs/eval_repr_ksub_make_a2f.yaml sbatch slurm/eval_representation.sh
python scripts/summarize_ksub.py --config configs/ksub_cifar100_a2f_test.yaml                  # and ..._maskcon_new_a2f_test.yaml, ksub_make_a2f.yaml
```

**Result (8 Dec 2026; summaries job 495417, git `ba1a68a`-dirty; test, seeds 0-2; conflicting images excluded as above).** `reports/cifar100/ksub_a2f_test/`,
`reports/ksub_maskcon_new_a2f_test/`, `reports/ksub_make_a2f/` (`summary.md`). Mean ± seed std; frozen DINOv3-L has no seed std, so the bar is 2 x a2f's std.

| dataset | run | ACC K-hat (R2) | NMI K-hat (R2) | ARI boot (R5) | var ratio (R4, lower better) | ACC oracle K | Recall@1 / fine probe | ACC own |
|---|---|---|---|---|---|---|---|---|
| CIFAR-100 | frozen | 0.778 | 0.764 | 0.891 | 0.773 | 0.892 | 0.923 / 0.961 | 0.791 ± 0.015 |
| | a2f | **0.858 ± 0.008** | **0.809 ± 0.006** | **0.978 ± 0.004** | **0.737 ± 0.004** | 0.886 ± 0.012 | 0.922 / 0.949 | 0.788 ± 0.017 |
| Cars `maskcon_new` | frozen | 0.660 | 0.848 | 0.874 | **0.429** | 0.800 | 0.935 / 0.950 | 0.719 ± 0.034 |
| | a2f | 0.679 ± 0.046 | 0.858 ± 0.011 | 0.890 ± 0.022 | 0.462 ± 0.009 | 0.810 ± 0.026 | 0.929 / 0.947 | 0.713 ± 0.042 |
| Cars make | frozen | 0.698 | 0.650 | 0.886 | **0.635** | 0.782 | 0.948 / 0.967 | 0.705 ± 0.004 |
| | a2f | **0.715 ± 0.006** | **0.706 ± 0.009** | 0.849 ± 0.025 | 0.692 ± 0.001 | **0.802 ± 0.004** | 0.938 / 0.963 | 0.705 ± 0.016 |

- **CIFAR-100: as expected from val.** a2f beats frozen on the primary metric (+0.080 R2 ACC K-hat) and on both secondaries (R5 +0.087,
  R4 -0.036). The cost: fine probe -0.012 and coarse probe 0.966 to 0.915. ACC own is level, because it is limited by the K estimate (K err 0.85 for both).
- **Cars `maskcon_new`: no difference, as expected.** R2 ACC K-hat +0.019 and R5 +0.016 lie well within the seed noise (bars 0.092 / 0.044);
  R4 is worse (+0.033). Only kNN coarse improves (0.944 to 0.974).
- **Cars make: a small gain on the primary metric, not expected from val.** R2 ACC K-hat +0.017 (bar 0.012), NMI K-hat +0.056, ACC oracle K
  +0.020. R5 is level (-0.037, bar 0.050), and R4, Recall@1 and fine probe are worse. This is reported as it came out, and nothing is changed for it.
- Reading: a2f's over-split training makes z easier for a label-free k-means to cut when the subclasses are coarse-grained and distinct (CIFAR-100).
  On Cars, the frozen space is already as good, and a2f spreads the subclasses (higher var ratio). With the run's own K-hat readout (ACC own) it is level with frozen on all three.

## Failure analysis on test (`configs/ksub_failures_*.yaml`; diagnostic, nothing chosen)
Where the best ksub runs fail against frozen DINOv3-L, from each run's own clusters and cached embeddings (`scripts/ksub_failures.py`,
CPU, minutes). Known K: maskcon_new (ksub final + the three highest test ACC own rows; references DINOv3-L k-means and diffusion maps),
CIFAR-100 (four highest test ACC own rows), make (ksub final). Unknown K: a1 and a2f on all three, against frozen k-means with the same
K-hat. The runs with the highest test ACC own were picked for diagnosis only, not model selection. A subclass fails when under half its test images
land in its Hungarian-matched own cluster; categories against the first reference: run only / shared / fixed. Conflicting images excluded
(Cars `maskcon_new` 211, make 154, CIFAR-100 90).
```
CONFIG=configs/ksub_failures_maskcon_new.yaml sbatch slurm/ksub_failures.sh   # and _cifar100, _make, each also with _unknown_k
```
Output: `reports/visualisations/ksub_failures_{maskcon_new,make}[_unknown_k]/`, `reports/cifar100/ksub_failures[_unknown_k]/` (figures are not
committed: they show dataset images; tables and summary.md are). Failed subclasses (mean over seeds):

| | reference | ksub runs |
|:--|:--|:--|
| maskcon_new, known K (196) | k-means 33, diffusion 22 | final 27 (8 new), sub_var_coarse01 diffusion 20, grid 25 / 28 |
| CIFAR-100, known K (100) | 4 | 3 each |
| make, known K (170 in multi-model makes) | 35 | final 32 |
| maskcon_new / CIFAR-100 / make, unknown K | 42 / 16 / 47 | a1 52 / 17 / 47, a2f 34 / 17 / 43 |

- Most failures are shared: near-twin subclasses (model years, trims, body styles of one model, rebadges; CIFAR boy / girl, willow / oak /
  maple, otter / beaver). ksub's own losses are merges of one close relative k-means kept apart (Maybach Landaulet into Bentley Supersports,
  Hyundai Accent into Sonata Hybrid, BMW X5 into X6), often in one or two seeds only.
- ksub lowers coarse confusion (maskcon_new Wagon -> Sedan 17% -> 3-5%); the exception is make, GMC -> Chevrolet 15% -> 26% (rebadges).
- Unknown K: the K-hat under-estimates (Cab 6.7 / 18; CIFAR aquatic_mammals, trees 2 / 5; make Audi 2 / 13) force the shared failures; a1
  adds Sedan failures by re-estimating K there (33 / 50).

## a2f with split_ad (spec, 13 Dec 2026, before any run)
The split test above chose `split_ad` on both Cars schemes (rule 1, val), but no ksub run used it; the chained K-hat run that followed
(docs/EXPERIMENT_EXEMPLAR.md, "Chaining inside ksub" and its correction) compared against `sil_pca50` only. This is the run the val rule calls for.
**Cars maskcon_new** (`configs/ksub_maskcon_new_split.yaml`): the `frozen` and `a2f` arms of `configs/ksub_maskcon_new_chain.yaml` with only the K
estimator changed (`split_k`, Anderson-Darling, PCA-50, k_max 60; training and readout). Seeds 0-2, val first. **Rule, fixed now:** to test if val
ACC own beats `a2f` with `sil_pca50` (0.743 ± 0.040) by more than 2 x the larger seed std, as the chained run. On test, scored once, against `a2f`
with `sil_pca50` (0.713 ± 0.042) and with the chained K-hat (0.813 ± 0.007); primary ACC own, a difference counts above 2 x the larger seed std.
**Cars make:** whichever estimator step 0 of "Chained K-hat on Cars make" picks (docs/EXPERIMENT_EXEMPLAR.md) is trained with `a2f` and scored
once on test against `reports/ksub_make_a2f/`. Conflicting images excluded (maskcon_new 211, make 154).
```
CONFIG=configs/ksub_maskcon_new_split.yaml sbatch -p a100 slurm/train_ksub.sh
CONFIG=configs/eval_repr_ksub_maskcon_new_split_val.yaml sbatch -p cpu --gres=none slurm/eval_representation.sh   # after training
python scripts/summarize_ksub.py --config configs/ksub_maskcon_new_split.yaml                                       # then _test.yaml
```

## Baselines on DINOv3-L: FALCON and GEORGE (spec, 13 Dec 2026, before any run)
**Question:** on the same backbone and with the same number of seeds, does ksub beat the two published methods it competes with:
FALCON (Grcić et al., ICML 2024; fine classes from coarse labels, K given) and GEORGE (Sohoni et al., NeurIPS 2020; subclasses by silhouette
K-hat, then group DRO)? Until now these ran on DINOv3-B with one seed, and ksub on DINOv3-L with three, so the comparison was not fair: the B -> L
change alone is worth about +0.07, and against its own backbone FALCON's gain on CIFAR-100 ACC oracle K (+0.027) equals ksub's.
The outcome decides the paper: a clear ksub win opens a method paper; a tie means the benchmark-and-analysis paper.
- **Runs:** CIFAR-100 and Cars `maskcon_new`, seeds 0-2, `configs/repr_{falcon,george}_large_{cifar100,maskcon_new}.yaml`: the DINOv3-B
  configs with only backbone, tag and seeds changed, as SCGM-G-L (`configs/repr_scgm_large_*.yaml`, already run). Not tuned: the recipe and
  every method setting are unchanged; last 4 blocks + head fine-tuned, 50 epochs, last epoch used. FALCON gets num_fine = 100 / 196 (uses K);
  GEORGE searches K up to max_k 7 / 52. Note the asymmetry: ksub trains a head on frozen DINOv3-L and its settings (tau_a, lambda_coarse) were
  chosen on val; the baselines fine-tune the backbone with published settings. It is reported, not corrected.
- **Scored once on test** (fit on train, no choice made): R1-R5 (`scripts/eval_representation.py`) of each run's embedding; and each method's
  own subclass assignment as "ACC own", like ksub's: FALCON's fine-head argmax on test (from its saved weights; a short scoring script, no change
  to training); GEORGE's own clusters (train images only, `scripts/eval_george_clusters.py` with reference frozen DINOv3-L), with K err.
- **References** (test, DINOv3-L, seeds 0-2): frozen DINOv3-L; SCGM-G-L; ksub known K (Cars final 0.820 ± 0.009 ACC oracle K, 0.813 ± 0.011 ACC
  own; CIFAR-100 `sub_var_coarse01` 0.919 ± 0.001 / 0.918 ± 0.001); ksub unknown K (`a2f`: Cars with the chained K-hat 0.813 ± 0.007 ACC own, and
  with `split_ad` if that run reaches test; CIFAR-100 0.788 ACC own, R2 ACC K-hat 0.858).
- **Comparisons and rule, fixed now:** known K: FALCON vs ksub known K on ACC oracle K and on ACC own. Unknown K: GEORGE's own clusters (ACC,
  K err) and its embedding's R2 ACC K-hat vs `a2f`. Also reported: coarse probe / kNN (ksub must not lose coarse accuracy). A difference counts
  above 2 x the larger seed std; "ksub wins" needs that on both datasets for the primary metric of the comparison (ACC oracle K for FALCON,
  ACC own for GEORGE). Conflicting images excluded (Cars 211, CIFAR-100 90).
```
CONFIG=configs/repr_falcon_large_cifar100.yaml    sbatch -p a100 -t 24:00:00 slurm/train_repr.sh
CONFIG=configs/repr_falcon_large_maskcon_new.yaml sbatch -p a100 -t 24:00:00 slurm/train_repr.sh
CONFIG=configs/repr_george_large_cifar100.yaml    sbatch -p a100 -t 24:00:00 slurm/train_george.sh
CONFIG=configs/repr_george_large_maskcon_new.yaml sbatch -p a100 -t 24:00:00 slurm/train_george.sh
```
Evaluation configs and the FALCON scoring script are written once training has finished.

### Result on Cars maskcon_new val (jobs 508935 train, 508936 R1-R5; `reports/ksub_maskcon_new_split_val/summary.md`)
Seeds 0-2; conflicting images excluded (211).

| val | ACC own | K err | ACC oracle K | ACC K-hat (R2) | ARI boot | probe coarse |
|---|---|---|---|---|---|---|
| frozen, `split_ad` | **0.806 ± 0.008** | 1.67 | 0.810 | 0.686 | **0.772** | **0.974** |
| `a2f`, `split_ad` | 0.795 ± 0.021 | 1.67 | **0.829 ± 0.005** | **0.722 ± 0.011** | 0.756 | 0.966 |
| `a2f`, `sil_pca50` (reference) | 0.743 ± 0.040 | 5.50 | | | | |
| `a2f`, chained K-hat (reference) | 0.836 | 2.33 | | | | |

**The gate fails:** +0.052 over `a2f` with `sil_pca50`, below the bar of 2 x 0.040 = 0.080; not scored on test. Training adds nothing with
this K-hat (`a2f` 0.795 vs frozen 0.806 at the same K), whereas with the chained K-hat it did (0.836 vs 0.812). Per class, `split_ad`
under-splits Cab (K 13.3 of 18: ACC own 0.64 for both arms). So on Cars maskcon_new the chained K-hat stays the better
estimator to train ksub with, though `split_ad` is the better pure K estimator on frozen features (lower K err, same frozen ACC own).

**Deviation, found before any scoring (14 Dec):** FALCON's fine head is not in its saved weights (`scripts/train_repr.py` saves only the
backbone's trainable parameters), so FALCON's own fine predictions (its "ACC own") cannot be scored from these runs; its comparison is
on R1-R5 (primary ACC oracle K, as fixed above). `scripts/eval_george_clusters.py` now takes the run name, seeds, report_dir and label
scheme from the config (it read the make scheme's fine labels whatever the run's scheme; only the make-scheme DINOv3-B run had been scored,
so no earlier result changes). Cars maskcon_new scoring:
```
CONFIG=configs/eval_repr_maskcon_new_baselines.yaml sbatch -p cpu --gres=none slurm/eval_representation.sh            # R1-R5 on test
CONFIG=configs/eval_george_clusters_maskcon_new_large.yaml sbatch -p cpu --gres=none slurm/eval_george_clusters.sh    # GEORGE's own clusters (train)
```

## Baselines on frozen DINOv3-L: FALCON and GEORGE with ksub's protocol (spec, 14 Dec 2026, before any run)
**Why.** FALCON fine-tuned on CIFAR-100 with DINOv3-L runs at ~1.8 h per epoch (each step embeds the image and 5 neighbours), ~90 h per seed:
job 509018 was cancelled after 8 of 50 epochs of seed 0. It also differs from ksub's protocol (ksub trains a head on cached frozen features).
Here both baselines get exactly ksub's inputs: same cached clean DINOv3-L features, no augmentation, ksub's residual head (width 2048) plus a
linear classifier (`scripts/train_frozen_baselines.py`, `configs/frozen_baselines_{cifar100,maskcon_new}.yaml`). Method settings unchanged
from the fine-tuned configs; the baselines' schedule (50 epochs, batch 256, lr 1e-3, warmup 3). Not tuned. Seeds 0-2, CIFAR-100 and Cars
maskcon_new; conflicting images excluded (90 / 211).
- FALCON: both views = f (no augmentation, so its strong / weak views coincide); neighbours from the 20 same-coarse nearest in f. Its own
  assignment = fine-classifier argmax (now saved), scored as "ACC own"; its z for R1-R5.
- GEORGE: ERM -> UMAP + GMM per coarse class on the ERM z (its own K) -> group DRO with a fresh head; z of both stages for R1-R5, its clusters
  scored with `scripts/eval_george_clusters.py`.
- Scored once on test, compared as fixed in "Baselines on DINOv3-L" above (primary: FALCON ACC oracle K and ACC own vs ksub known K; GEORGE
  ACC own and K err vs `a2f`; a difference counts above 2 x the larger seed std, on both datasets). The fine-tuned runs stay as the
  "published recipe" variant (Cars only; CIFAR-100 fine-tuned FALCON is not run).

**Bug found while writing this (14 Dec): FALCON's EMA teacher was never updated** (`Falcon.loss` never called `ema.update()`, unlike
MaskCon). Its pseudo-labels, neighbour targets and the fine -> coarse assignment M all came from the network at initialisation (pretrained
backbone + random fine head) for the whole run. Fixed in `lsgen/methods/repr/falcon.py` (update every step, as MaskCon), with a test.
**Every FALCON result so far is affected**: DINOv3-B on make / maskcon / maskcon_new / CIFAR-100, the BREEDS milestone 4 runs
(docs/EXPERIMENT_BREEDS.md) and the fine-tuned DINOv3-L Cars runs above (job 509019). They are to be read as "FALCON without its EMA teacher"
until re-run. The frozen-feature runs here use the fixed code.
```
CONFIG=configs/frozen_baselines_maskcon_new.yaml sbatch slurm/train_frozen_baselines.sh
CONFIG=configs/frozen_baselines_cifar100.yaml    sbatch slurm/train_frozen_baselines.sh
```

### Results (14 Dec 2026; test, DINOv3-L, seeds 0-2; conflicting images excluded: Cars 211, CIFAR-100 90)
Frozen-feature runs: jobs 510817 / 510818 train, 510823 / 510826 R1-R5, 510824 GEORGE clusters, 510825 / 510828 summaries
(`reports/frozen_baselines/summary.md`, `reports/cifar100/frozen_baselines/summary.md`). Fine-tuned runs: 509019 / 509020 / 509021 train,
509952 / 510807 R1-R5, 510806 / 511503 GEORGE clusters (511504 frozen CIFAR-100: 0.592 ± 0.019, as the training-time value) (`reports/repr_maskcon_new/`, `reports/cifar100/repr/`). GEORGE "ACC own" is on train
(its clusters are fit there); ksub's is on test.

**Frozen-feature baselines collapse.** With ksub's head trained by a coarse loss for 50 epochs on cached features, the coarse-supervised
representation loses its within-class structure (d1/d2 0.04 Cars, 0.08 CIFAR-100, vs 0.88 / 0.92 frozen) and k-means on it is near chance:

| (test) | Cars ACC oracle K | Cars ACC own | Cars K err | CIFAR ACC oracle K | CIFAR ACC own | CIFAR K err |
|---|---|---|---|---|---|---|
| frozen DINOv3-L | 0.800 | | | 0.892 | | |
| FALCON (frozen) | 0.193 ± 0.006 | 0.083 ± 0.000 | 23.5 | 0.227 ± 0.001 | 0.215 ± 0.000 | 4.0 |
| GEORGE ERM (frozen) | 0.181 ± 0.004 | | | 0.226 ± 0.002 | | |
| GEORGE (frozen) | 0.246 ± 0.028 | 0.295 ± 0.033 | 18.1 | 0.236 ± 0.001 | 0.592 ± 0.023 | 1.43 |
| ksub known K | 0.820 ± 0.009 | 0.813 ± 0.011 | | 0.919 ± 0.001 | 0.918 ± 0.001 | |
| ksub a2f (unknown K) | 0.830 ± 0.007 | 0.813 ± 0.007 | 2.33 | 0.886 ± 0.012 | 0.788 ± 0.017 | 0.85 |

FALCON's fine head puts every image of a coarse class into one fine class (K err = mean K_c - 1 on both datasets): its entropy term on the mean
prediction is met by spreading each image's probability over its parent's fine classes without separating images. By the fixed rule ksub wins
both comparisons on both datasets, but against collapsed baselines: this says the baselines do not work under ksub's protocol (no augmentation,
coarse loss on a wide head), not that ksub beats the methods. Not tuned to rescue them (as specified).

**Fine-tuned baselines (published recipe) are healthy** (FALCON still without its EMA teacher):

| (test) | Recall@1 | fine probe | ACC oracle K | ACC K-hat (R2) | GEORGE own clusters (train): ACC, mean K |
|---|---|---|---|---|---|
| Cars frozen DINOv3-L | 0.935 | 0.950 | 0.800 | 0.660 | |
| Cars FALCON | 0.932 ± 0.004 | 0.952 ± 0.002 | 0.791 ± 0.002 | 0.700 ± 0.007 | |
| Cars GEORGE ERM | 0.930 ± 0.001 | 0.955 ± 0.000 | 0.780 ± 0.008 | 0.654 ± 0.003 | |
| Cars GEORGE | 0.933 ± 0.001 | 0.955 ± 0.001 | 0.791 ± 0.002 | 0.675 ± 0.028 | 0.786 ± 0.011, 23.0 (true 24.5) |
| CIFAR frozen DINOv3-L | 0.923 | 0.961 | 0.892 | 0.778 | |
| CIFAR GEORGE ERM | 0.939 ± 0.000 | 0.965 ± 0.001 | 0.906 ± 0.001 | 0.801 ± 0.004 | |
| CIFAR GEORGE | 0.939 ± 0.001 | 0.965 ± 0.001 | 0.908 ± 0.001 | 0.786 ± 0.017 | 0.790 ± 0.002, 4.6 (true 5) |

- **FALCON vs ksub known K (ACC oracle K):** Cars 0.791 vs 0.820, ksub +0.029 > 2 x 0.009; CIFAR-100 fine-tuned FALCON not run. Not decided
  on both datasets; FALCON without its teacher. **Superseded by the re-run with the teacher below: a tie on this metric.**
- **GEORGE vs a2f (ACC own):** Cars 0.786 vs 0.813, +0.027 > 2 x 0.011 (ksub); CIFAR-100 0.790 vs 0.788, tie. **Not a ksub win** by the rule.
  On R2 ACC K-hat a2f leads on both (Cars 0.701 vs 0.675, CIFAR 0.858 vs 0.786), but that is the secondary metric.

**FALCON re-run with its EMA teacher (spec, 15 Dec 2026, before the run).** Fine-tuned Cars FALCON, `configs/repr_falcon_large_maskcon_new.yaml`
unchanged, with the fixed code (job 512605 after `make test` 512604; R1-R5 on test 512606). `scripts/train_repr.py` now also saves the head and
FALCON's own assignment (fine-head argmax, `ksub_clusters/<run>.csv`), so FALCON gets ACC own and K err. The runs overwrite the teacherless
`falcon_bodytype_new_large_s*` features and reports (the earlier numbers stay in the table above and in git). Compared as fixed above: ACC oracle K
and ACC own vs ksub known K (0.820 ± 0.009 / 0.813 ± 0.011), a difference counts above 2 x the larger seed std.

**Result (15 Dec 2026; test, seeds 0-2; 211 conflicting images excluded).** Jobs actually used: `make test` 512627 (512604 failed on the
allow list, fixed in 4ed4ead), training 512748 (512628 cancelled after 39 min: 17-18 min/epoch, waiting on NFS; restarted with the same config and
the images copied to node memory, the first two epoch losses identical), R1-R5 512749, own assignment 513630 (`own_accuracy` of
`scripts/summarize_ksub.py` on `ksub_clusters/falcon_bodytype_new_large_s*.csv`, K from train). R1-R5 in `reports/repr_maskcon_new/`.

| Cars maskcon_new (test) | Recall@1 | fine probe | ACC oracle K | ACC K-hat (R2) | ACC own | K err |
|---|---|---|---|---|---|---|
| FALCON, no teacher (bug) | 0.932 ± 0.004 | 0.952 ± 0.002 | 0.791 ± 0.002 | 0.700 ± 0.007 | not saved | |
| **FALCON, teacher fixed** | 0.934 ± 0.002 | 0.952 ± 0.000 | 0.804 ± 0.012 | 0.711 ± 0.005 | 0.637 ± 0.020 | 5.6 |
| ksub known K | | | 0.820 ± 0.009 | | 0.813 ± 0.011 | |
| ksub a2f (unknown K) | | | 0.830 ± 0.007 | 0.701 | 0.813 ± 0.007 | 2.33 |

FALCON per seed (0, 1, 2): ACC oracle K 0.795, 0.818, 0.800; ACC own 0.655, 0.616, 0.639; K err 6.0, 5.5, 5.4.
- **ACC oracle K: tie** (0.804 vs 0.820: 0.016 < 2 x 0.012). The earlier ksub lead on this metric was against the broken FALCON.
- **ACC own: ksub** (0.637 vs 0.813: 0.176 > 2 x 0.020). FALCON's fine head uses about 162 of its 196 fine classes (20.2 per body type, true 24.5),
  too few in the large classes (30-33 of 50, 24-26 of 36).
- The two own assignments do not get the same information: FALCON is given only the total, 196, and ksub known K the K_c of every class. a2f, which is
  given neither, also reaches 0.813.
- Teacher vs no teacher: ACC oracle K +0.013 (< 2 x 0.012) and ACC K-hat +0.011 (< 2 x 0.007): no measurable change.
- One dataset only: fine-tuned FALCON is not run on CIFAR-100, so the two-dataset rule stays undecided.

## Pooled K-hat (spec, 18 Dec 2026, before any run)
**Why.** Every K estimator so far decides each coarse class alone and fails in a few classes: it takes the strongest split (silhouette and
stability: K-hat 2 for trees, aquatic_mammals, wolf, vegetable) or the finest one it can detect (split tests, eigengap, SUSTAIN). The
per-class silhouette K-hat is about right in the typical class and wrong in outliers: its median images per cluster is 37.7 on Cars `maskcon_new`
(true 36.9) and 1,154 on Living-17 (true 1,155). No estimator works on every benchmark (rule 2 of the split test above), and the choice per
benchmark was made with val fine labels.

**Idea.** Estimate one granularity for the dataset and derive every K_c from it (`pooled_k`, `lsgen/eval/representation.py`; criterion
`pooled` of `estimate_k`). Label-free: the frozen train features, the coarse labels and the class sizes n_c.
1. Per class, the silhouette K-hat on its PCA-50 (`select_k`, k_max 60: `sil_pca50`).
2. m = the median over **all** coarse classes of the images per cluster n_c / K-hat_c.
3. `sil_pool`: K_c = round(n_c / m), at least 1. `sil_pool_tol` (**primary**): the K closest to n_c / m among those whose silhouette is
   >= 0.9 x the class's best; a class whose best silhouette is below SIL_MIN keeps its own K-hat. A class is only moved to a K that its own
   silhouette nearly supports.

**Assumption, stated now:** the subclasses of a dataset have similar numbers of images. Every benchmark here is built that way (about 38 train
images per subclass on Cars, 450 on CIFAR-100, 1,160 on BREEDS), so a pass says the rule works on balanced benchmarks, not that it finds the
granularity from the features. The control below measures what happens when coarse classes are not balanced.

**Known before the run (17 Dec 2026).**
- K err of `sil_pool` computed from the existing per-class K-hats (`reports/**/kest_*_val/per_class.csv`, 3 seeds; no new clustering):
  Cars `maskcon_new` 0.75 (per class 5.50), make 0.34 (2.08), CIFAR-100 1.00 (3.05; every class gets 6), Living-17 0.00 (1.96), Entity-30 0.61
  (1.56). That median used only the classes with K_c >= 2; the implementation uses all coarse classes, which matters on make (single-model makes).
- A quick check on train (seed 0, Cars `maskcon_new` and CIFAR-100): with every coarse class subsampled to 30-100%, K err of `sil_pool` is
  6.5 / 1.85 (per class 6.1 / 2.25) and of `sil_pool_tol` 4.5 / 1.65. Pooling a geometric quantity instead of the size (within-cluster spread,
  centroid separation, explained variance) gave K err 4-12 on Cars and is not run here.
- **The silhouette base and the tolerance 0.1 (the value of `sil_up`) were chosen after seeing these K errors, which use the true K.** Val ACC own
  of the pooled arms has not been seen. Test is not used.

**Step 0** (`configs/kest_pool_<benchmark>.yaml`, `scripts/compare_k_estimators.py`; val, frozen DINOv3-L, seeds 0-2): `sil_pca50`, `sil_pool`,
`sil_pool_tol` on all five benchmarks; K err, under, bias, val ACC own of ksub's frozen readout. References, the best val ACC own so far with the
same script, features and seeds: Cars `maskcon_new` `chain` 0.812 ± 0.014 (K err 2.33), Cars make `chain` 0.794 ± 0.004 (0.84), CIFAR-100
`stability` 0.792 ± 0.014 (0.85), Living-17 `sil_full` 0.799 ± 0.013 (1.00), Entity-30 `sil_pca50` 0.855 ± 0.008 (1.56).
**Rules, fixed now:**
1. **One estimator for all** (rule 2 of the split test): `sil_pool_tol` qualifies if on every benchmark its mean val ACC own is at least the
   reference's minus one seed std of that reference. If it does not and `sil_pool` does, `sil_pool` is carried forward instead, reported as the
   weaker choice (it is wrong by construction when coarse classes are not balanced).
2. **Gain:** on a benchmark an arm beats the reference if its val ACC own is higher by more than 2 x the larger seed std.
3. **Imbalance control** (`configs/kest_pool_tail_{maskcon_new,cifar100}.yaml`: every coarse class keeps a random 30-100% of its train images,
   drawn per class and seed with coarse labels only, `class_keep`; val unchanged; the benchmark's current estimator is rerun on the same
   subsample). Not a gate. An arm is robust to class imbalance on a benchmark if its val ACC own is not below `sil_pca50`'s by more than
   2 x the larger seed std. The result is reported next to step 0 and scopes any claim.

**Step 1, only if rule 1 holds (a separate milestone):** `a2f` unchanged except `k_estimator` = the qualifying arm (training with 2 x the pooled
K, frozen readout with the pooled K), on every benchmark, scored once on test against that benchmark's existing `a2f` test row; primary ACC own,
a difference counts above 2 x the larger seed std. Its configs are written then. Conflicting images are excluded on every benchmark (`load_split`).
```
python -m pytest -q tests/test_representation.py tests/test_ksub.py
for d in maskcon_new make cifar100 breeds_living17; do CONFIG=configs/kest_pool_$d.yaml sbatch -p cpu --gres=none slurm/compare_k_estimators.sh; done
CONFIG=configs/kest_pool_breeds_entity30.yaml sbatch -p cpu --gres=none --mem=128G slurm/compare_k_estimators.sh
for d in maskcon_new cifar100; do CONFIG=configs/kest_pool_tail_$d.yaml sbatch -p cpu --gres=none slurm/compare_k_estimators.sh; done
```
Output: `reports/kest_pool_{maskcon_new,make}_val/`, `reports/{cifar100,breeds_living17,breeds_entity30}/kest_pool_val/`,
`reports/kest_pool_tail_maskcon_new_val/`, `reports/cifar100/kest_pool_tail_val/` (`summary.md`, `summary.csv`, `per_class.csv`).

### Step 0 result (18 Dec 2026; jobs 519672-519676, control 519677 / 519678; git `61545af`-dirty): rule 1 fails on Cars make, no step 1
`reports/kest_pool_{maskcon_new,make}_val/`, `reports/{cifar100,breeds_living17,breeds_entity30}/kest_pool_val/`; control
`reports/kest_pool_tail_maskcon_new_val/`, `reports/cifar100/kest_pool_tail_val/`. Val, frozen DINOv3-L, mean ± std of 3 seeds, macro over coarse
classes with K_c >= 2; K err in brackets. Conflicting images excluded on every benchmark (counts in each summary). Known K = k-means with K_c
on the same features and split (`acc` of `reports/**/encoder_gate*_val/`).

| val ACC own (K err) | Cars `maskcon_new` | Cars make | CIFAR-100 | Living-17 | Entity-30 |
|---|---|---|---|---|---|
| reference (best so far) | `chain` 0.812 ± 0.014 (2.33) | `chain` 0.794 ± 0.004 (0.84) | `stability` 0.792 ± 0.014 (0.85) | `sil_full` 0.799 ± 0.013 (1.00) | `sil_pca50` 0.855 ± 0.008 (1.56) |
| `sil_pca50` (per class) | 0.748 ± 0.034 (5.50) | 0.727 ± 0.003 (2.08) | 0.721 ± 0.007 (3.05) | 0.778 ± 0.009 (1.96) | 0.855 ± 0.008 (1.56) |
| `sil_pool` | 0.807 ± 0.008 (0.75) | 0.752 ± 0.010 (2.74) | **0.828 ± 0.003** (1.00) | **0.870 ± 0.000** (0.00) | 0.885 ± 0.019 (0.61) |
| `sil_pool_tol` (primary) | 0.810 ± 0.007 (1.00) | 0.733 ± 0.011 (2.39) | 0.779 ± 0.003 (1.95) | **0.828 ± 0.003** (0.55) | 0.884 ± 0.020 (0.63) |
| known K (uses K) | 0.818 | 0.801 | 0.907 | 0.870 | 0.906 |

- **Rule 1 (one estimator for all): fails for both arms, on Cars make only.** `sil_pool_tol` is within one seed std of the reference on four
  benchmarks (bars 0.798 / 0.778 / 0.786 / 0.847) and 0.061 below it on make (bar 0.790); `sil_pool` likewise, 0.042 below on make. By the
  rule there is no single estimator, and step 1 is not run.
- **Why make fails:** 19 of its 49 coarse classes have one subclass, and silhouette cannot return 1 unless it falls back to the gap statistic. Their
  images per cluster are too low and pull the median down (m 23.6-28.2 per seed, true 38.5), so `sil_pool` over-estimates K in 93% of the scored
  makes. This is the risk stated under "Known before the run".
- **Rule 2 (gain, bold):** `sil_pool` beats the reference on CIFAR-100 (+0.036, bar 0.028) and Living-17 (+0.071, bar 0.026), where it equals the
  known-K value; on Entity-30 it is +0.030 (bar 0.038: not resolved, seed std 0.019) and on Cars `maskcon_new` level. `sil_pool_tol` only on Living-17 (+0.029).
- **The primary arm was the wrong choice of the two.** The classes that matter most are those whose own silhouette clearly prefers another K:
  CIFAR-100 people (K-hat 20), trees and aquatic_mammals (2), Living-17 wolf (2), fox (3). No K near n_c / m is within 10% of their best
  silhouette, so `sil_pool_tol` leaves them unchanged (people 0.29, trees 0.40, wolf 0.44), and `sil_pool` moves them (0.64, 0.69, 0.90).
- **CIFAR-100:** every class gets K = 6 for 5 (as computed in advance), which still costs 0.08 against known K.
- **`sil_pca50` reproduces the earlier runs** on all five (0.748, 0.727, 0.721, 0.778, 0.855), so the `select_k` refactor changed nothing.

**Imbalance control** (rule 3; each coarse class keeps a random 30-100% of its train images; val unchanged):

| val ACC own (K err) | Cars `maskcon_new` | CIFAR-100 |
|---|---|---|
| `sil_pca50` (per class) | 0.725 ± 0.031 (6.13) | 0.752 ± 0.011 (2.18) |
| `sil_pool` | 0.753 ± 0.020 (5.71) | 0.754 ± 0.021 (1.60) |
| `sil_pool_tol` | 0.781 ± 0.010 (4.04) | 0.785 ± 0.011 (1.57) |
| the benchmark's estimator | `chain` 0.722 ± 0.043 (5.54) | `stability` 0.787 ± 0.022 (0.88) |

- **Both arms are robust by the rule:** neither is below `sil_pca50` (Cars +0.028 / +0.056, CIFAR-100 +0.002 / +0.033; bars 0.062 and 0.042, so
  none of these is a resolved gain either). Here the order of the two arms is reversed: the tolerance protects when n_c / m is wrong.
- **The gain of `sil_pool` is gone:** from +0.059 / +0.107 over `sil_pca50` on the balanced benchmarks to +0.028 / +0.002. Its advantage depends on
  balanced coarse classes, as stated in the assumption.
- **`chain` also depends on the balance:** on Cars it falls from 0.812 to 0.722 and under-estimates K in 79% of the classes (bias -5.4), since a fixed
  walk length reaches a fixed number of images. `stability` on CIFAR-100 is unaffected (0.787; 0.792 balanced).

**Reading.** On the four benchmarks without single-subclass classes, one fixed rule (`sil_pool`) matches or beats estimators that were chosen per
benchmark with val fine labels, and on Living-17 it closes the unknown-K gap. It does so through the benchmarks' equal subclass sizes: it fails
where a class has one subclass (make) and loses its advantage when coarse classes are subsampled. Not decided here, and each would be a new spec:
whether `sil_pool` enters ksub per benchmark by the existing per-benchmark rule (lowest K err: it would be chosen on Cars `maskcon_new`,
Living-17 and Entity-30), and whether single-subclass classes can be handled.

## a2f with the pooled K-hat on test (spec, 18 Dec 2026, before any run)
**Scope, and how it departs from step 0.** Rule 1 of "Pooled K-hat" failed, so its step 1 (one estimator on every benchmark) is not run. This is a
narrower run, decided after step 0: `a2f` with `sil_pool` on the four benchmarks where `sil_pool` met rule 1's bar on val (mean val ACC own at
least the reference's minus one seed std): Cars `maskcon_new`, CIFAR-100, Living-17, Entity-30. Cars make keeps its chained K-hat. Both choices
(these benchmarks, and `sil_pool` rather than the primary `sil_pool_tol`) were made with val fine labels, as every K-hat choice so far; no pooled
arm has been scored on test. The assumption of step 0 stands: subclasses of similar size, and the gain disappears under the imbalance control.

**Runs** (`configs/ksub_{maskcon_new,cifar100,breeds_living17,breeds_entity30}_pool.yaml`): each benchmark's existing `a2f` config, unchanged
except `k_estimator: {criterion: pooled}` and k_max 60 (Cars had 150 for `chain`). Seeds 0-2, coarse labels only.
- `frozen`: k-means with the pooled K-hat on the frozen train features (`readout: frozen`, so it uses exactly the K-hat of `a2f`).
- `a2f`: trained with 2 x the pooled K-hat, readout with the pooled K-hat (k-means on the trained train z).
No val choice and no arm is changed afterwards: scored **once on test**. Conflicting images excluded on every benchmark (`load_split`).

**References, test (the existing unknown-K rows; mean ± std of 3 seeds):**

| | Cars `maskcon_new` | CIFAR-100 | Living-17 | Entity-30 |
|---|---|---|---|---|
| K estimator (chosen per benchmark on val) | `chain` | `stability` | `sil_full` | `stability` |
| `a2f` ACC own (K err) | 0.813 ± 0.007 (2.33) | 0.788 ± 0.017 (0.85) | 0.809 ± 0.012 (1.00) | 0.844 ± 0.020 (0.93) |
| `a2f` R2 ACC K-hat | 0.701 ± 0.010 | 0.858 ± 0.008 | 0.848 ± 0.010 | 0.880 ± 0.012 |
| `frozen` ACC own at its K-hat | 0.788 ± 0.009 | 0.791 ± 0.015 | 0.804 ± 0.011 | 0.848 ± 0.017 |

From `reports/ksub_maskcon_new_chain_test/`, `reports/cifar100/ksub_a2f_test/`, `reports/{breeds_living17,breeds_entity30}/ksub_khat_test/`.

**Primary: ACC own** (the run's own clusters with its own K). Secondary: R2 ACC K-hat, ACC oracle K, ARI boot, K err.
**Rules, fixed now** (a difference counts above 2 x the larger seed std):
1. Per benchmark, pooled `a2f` beats, is level with, or is below the existing `a2f` row on ACC own.
2. **One rule for four benchmarks:** holds if pooled `a2f` is below the existing row on none of the four. It then replaces the per-benchmark
   estimators in the unknown-K row of these four, reported with the equal-size assumption and the imbalance control of step 0.
3. Training: pooled `a2f` against pooled `frozen` (same K) on ACC own, and on R2 ACC K-hat as secondary.

**Expected, written now:** `a2f`'s ACC own has followed the frozen readout at the same K (0.813 / 0.788 / 0.809 / 0.844 against 0.788 / 0.791 /
0.804 / 0.848), and the val frozen readout with `sil_pool` is 0.807 / 0.828 / 0.870 / 0.885. So: a gain on CIFAR-100 and Living-17, a gain or level
on Entity-30, level on Cars.
```
CONFIG=configs/ksub_maskcon_new_pool.yaml sbatch slurm/train_ksub.sh          # likewise breeds_living17
CONFIG=configs/ksub_cifar100_pool.yaml sbatch --time=12:00:00 slurm/train_ksub.sh   # about 1 h 45 min per a2f seed
CONFIG=configs/ksub_breeds_entity30_pool.yaml sbatch --mem=64G --time=12:00:00 slurm/train_ksub.sh
CONFIG=configs/eval_repr_ksub_maskcon_new_pool_test.yaml sbatch -p cpu --gres=none -c 16 --time=08:00:00 slurm/eval_representation.sh   # likewise cifar100
CONFIG=configs/eval_repr_ksub_breeds_living17_pool_test.yaml sbatch -p cpu --gres=none -c 16 --time=08:00:00 --mem=48G slurm/eval_representation.sh   # likewise breeds_entity30
python scripts/summarize_ksub.py --config configs/ksub_maskcon_new_pool.yaml   # likewise the other three
```
Output: `reports/ksub_maskcon_new_pool_test/`, `reports/{cifar100,breeds_living17,breeds_entity30}/ksub_pool_test/`.

### Result (19 Dec 2026; test, scored once): no benchmark below its existing row, rule 2 holds
`reports/ksub_maskcon_new_pool_test/`, `reports/{cifar100,breeds_living17,breeds_entity30}/ksub_pool_test/`. Test, DINOv3-L, mean ± std of 3 seeds,
macro over coarse classes. Conflicting images excluded on every benchmark (Cars 211, CIFAR-100 90, Living-17 1215, Entity-30 1312; per split in
each summary). Training at git `2d99575`-dirty (CIFAR-100 `f3288e1`-dirty), R1-R5 at `f3288e1`-dirty.
Jobs: training 519921 / 521739 / 519923 / 519924, R1-R5 519925 / 521740 / 522026 / 519928 (Cars / CIFAR-100 / Living-17 / Entity-30). Two reruns,
no partial output used: CIFAR-100 training 519922 stopped on a full disk quota while writing seed 1 (all three seeds retrained in 521739), and the
Living-17 R1-R5 job 519927 was lost to a node failure after 10 min.

| | Cars `maskcon_new` | CIFAR-100 | Living-17 | Entity-30 |
|---|---|---|---|---|
| existing `a2f` ACC own (K err) | 0.813 ± 0.007 (2.33) | 0.788 ± 0.017 (0.85) | 0.809 ± 0.012 (1.00) | 0.844 ± 0.020 (0.93) |
| pooled `a2f` ACC own (K err) | 0.816 ± 0.014 (0.75) | **0.838 ± 0.002** (1.00) | **0.876 ± 0.008** (0.00) | **0.884 ± 0.020** (0.61) |
| difference (bar = 2 x larger std) | +0.003 (0.028) | +0.049 (0.034) | +0.067 (0.024) | +0.040 (0.039) |
| rule 1 | level | gain | gain | gain, at the bar |
| pooled `frozen` ACC own (same K) | 0.790 ± 0.006 | 0.826 ± 0.003 | 0.862 ± 0.001 | 0.884 ± 0.016 |
| `a2f` - `frozen`, pooled (bar) | +0.026 (0.028) | +0.012 (0.007) | +0.014 (0.016) | -0.000 (0.039) |
| R2 ACC K-hat: existing / pooled `a2f` / `frozen` | 0.773 ± 0.023 / 0.754 ± 0.018 / 0.711 | 0.858 ± 0.008 / 0.875 ± 0.012 / 0.774 | 0.848 ± 0.010 / 0.856 ± 0.008 / 0.763 | 0.880 ± 0.012 / 0.896 ± 0.003 / 0.812 |
| ACC oracle K: existing / pooled `a2f` | 0.830 ± 0.007 / 0.834 ± 0.019 | 0.886 ± 0.012 / 0.909 ± 0.007 | 0.877 ± 0.007 / 0.878 ± 0.008 | 0.891 ± 0.010 / 0.905 ± 0.004 |
| ARI boot: existing / pooled `a2f` | 0.916 / 0.926 | 0.978 / 0.985 | 0.986 / 0.982 | 0.968 / 0.988 |

**R2 ACC K-hat changed definition between the spec and this scoring** (`605d4ea`: the evaluator's K-hat search range went from 25 to 60). Every
value above is on the new range; the existing rows are read from their tables as rescored by `scripts/rescore_repr.py` on 18-19 Dec. This moves
one reference of the spec: Cars 0.701 -> 0.773 (the other three agree to three decimals). ACC own, the primary, does not depend on it.

- **Rule 1.** Level on Cars, a gain on CIFAR-100 and Living-17, a gain on Entity-30 that clears the bar by 0.0005 (seed 1 has K err 0.00 and
  0.906; the other two seeds 0.876 and 0.869), so on Entity-30 it should be read as "level to a gain". As expected in the spec on all four.
- **Rule 2 holds:** pooled `a2f` is below the existing row on none of the four. One label-free rule (per-class silhouette K-hat, then one
  median subclass size for the dataset) replaces `chain` / `stability` / `sil_full` / `stability` in the unknown-K row of these four benchmarks.
  Cars make keeps `chain` (step 0).
- **Rule 3, training.** At the same pooled K, `a2f` is above `frozen` on ACC own only on CIFAR-100 (+0.012, a small std); on Cars and Living-17
  the difference is just under the bar, on Entity-30 it is zero. On the secondary R2 ACC K-hat, `a2f` is above `frozen` on all four
  (+0.043 / +0.101 / +0.093 / +0.084), as in the existing rows.
- **Where the gain comes from.** From the K of the readout, not from training: the pooled `frozen` row alone is 0.790 / 0.826 / 0.862 / 0.884
  against 0.788 / 0.791 / 0.804 / 0.848 for `frozen` at the existing K-hat. The secondary columns of pooled against existing `a2f` are all within
  the bar (the two differ in training only through K train = 2 x K-hat).
- **K err is not what improves on CIFAR-100:** the pooled K is 6 for every class and seed (true 5; K err 1.00 against 0.85), yet ACC own is
  higher: the existing K-hat under-splits four classes (aquatic mammals, food containers, small mammals, trees: K 2 to 2.7, ACC own 0.39 to
  0.52), the pooled K over-splits every class by one. Living-17 gets K exactly right for every class and seed.

**What can be claimed, and what not.** The row holds for benchmarks with subclasses of similar size: the rule assumes it, the imbalance control of
step 0 removes the gain of plain pooling, and Cars make (19 of 49 makes with one subclass) fails it. The pooled arm (`sil_pool`, not the primary
`sil_pool_tol`) and the four benchmarks were chosen with val fine labels after step 0; test was scored once, with nothing changed afterwards.

## LeJEPA on DINOv3-L (spec, 21 Dec 2026, before any run)
**Question.** LeJEPA is the one label-free fine-tuning baseline, and so far it ran only on DINOv3-B (seed 0), while ksub and the other
competitors (FALCON, GEORGE, SCGM-G) are on DINOv3-L with 3 seeds. (1) With the same backbone and seeds, does LeJEPA's label-free adaptation
give better subclass structure than frozen DINOv3-L? (2) Do ksub's results change if the frozen features it trains on are LeJEPA-L's instead of DINOv3-L's?

**Step 1, LeJEPA-L vs frozen DINOv3-L (R1-R5).** `configs/repr_lejepa_large_{maskcon_new,cifar100,breeds_living17,breeds_entity30}.yaml`:
the DINOv3-B lejepa entry and recipe with only backbone, tag and seeds (0-2) changed, as FALCON-L / SCGM-G-L. Not tuned: last 4 blocks +
final norm + head, 50 epochs, batch 256 x 2 views, last epoch used. Scored once on test by the baselines' eval configs
(`configs/eval_repr_{maskcon_new,cifar100,breeds_living17,breeds_entity30}_baselines.yaml`). Primary: R2 ACC K-hat. Secondary: ACC oracle K,
ARI boot, coarse kNN / probe. References (test, frozen DINOv3-L): R2 ACC K-hat 0.711 / 0.774 / 0.763 / 0.812, ACC oracle K 0.800 / 0.892 /
0.877 / 0.883 (Cars / CIFAR-100 / Living-17 / Entity-30).

**Step 2, ksub on LeJEPA-L features.** `configs/ksub_{...}_lejepa_pool.yaml`: the pooled-K-hat `a2f` configs of "a2f with the pooled K-hat on
test" with only backbone (the seed-0 LeJEPA-L features), tag and report_dir changed. All ksub settings are the ones chosen on DINOv3-L and
are not tuned again. K-hat is estimated on the LeJEPA-L features. Seeds 0-2 are ksub seeds on one backbone seed, so their std leaves out
LeJEPA's seed variance. Scored once on test. Primary: ACC own against the pooled `a2f` row on DINOv3-L (0.816 / 0.838 / 0.876 / 0.884).
Also reported: the `frozen` arm (k-means with the pooled K-hat on the LeJEPA-L features) against the pooled `frozen` row (0.790 / 0.826 / 0.862 / 0.884).

**Rule, fixed now.** A difference counts if it is above 2 x the larger seed std. Per benchmark the result is a gain, level or below. Asymmetry,
reported and not corrected: ksub's settings were chosen on DINOv3-L features, and LeJEPA's recipe is the controlled baseline recipe (2 views),
not the paper's multi-crop one.

**Expected, written now:** on DINOv3-B, LeJEPA was below its own frozen backbone on ACC oracle K on every benchmark scored (Cars 0.688 vs 0.727,
CIFAR-100 0.838 vs 0.849, Living-17 0.772 vs 0.818). So step 1 is expected to give level or below on all four, and step 2 level or below.
A gain in step 2 without one in step 1 would mean ksub's head benefits from the adaptation even when k-means does not.

Conflicting images excluded on every benchmark (`load_split`). Training cost on rtx (LeJEPA-B: 1.6 h Living-17, 5.7 h Entity-30; L about 3x):
Entity-30 runs one seed per 24 h job (`SEEDS`).
```
CONFIG=configs/repr_lejepa_large_maskcon_new.yaml sbatch slurm/train_repr.sh
CONFIG=configs/repr_lejepa_large_cifar100.yaml sbatch --time=24:00:00 slurm/train_repr.sh                 # likewise breeds_living17
for s in 0 1 2; do CONFIG=configs/repr_lejepa_large_breeds_entity30.yaml SEEDS=$s sbatch --time=24:00:00 --mem=64G slurm/train_repr.sh; done
CONFIG=configs/eval_repr_maskcon_new_baselines.yaml sbatch slurm/eval_representation.sh                   # likewise cifar100, breeds_living17, breeds_entity30
CONFIG=configs/ksub_maskcon_new_lejepa_pool.yaml sbatch slurm/train_ksub.sh                               # after seed 0; commands per benchmark in each config
```

### Result (22 Dec 2026; test, scored once): LeJEPA-L does not beat frozen DINOv3-L, and ksub on it is level or below
Jobs: training 528912-528917, R1-R5 528918-528921, ksub 528922-528925, ksub R1-R5 528926-528929 (Cars / CIFAR-100 / Living-17 / Entity-30;
Entity-30 one seed per job); git `cad520f`. All completed, no rerun. Mean ± std (ddof 1) of 3 seeds, macro over coarse classes. Conflicting images
excluded on every benchmark (Cars 211, CIFAR-100 90, Living-17 1215, Entity-30 1312). Training time on rtx: 1.1 / 6.4 / 11.0 h for 3 seeds, 12.9 h per Entity-30 seed.
R1-R5 in `reports/{repr_maskcon_new,cifar100/repr,breeds_living17/repr,breeds_entity30/repr}/lejepa*_large_s*`; ksub in
`reports/ksub_maskcon_new_lejepa_pool_test/`, `reports/{cifar100,breeds_living17,breeds_entity30}/ksub_lejepa_pool_test/`.

**Step 1, LeJEPA-L against frozen DINOv3-L** (bar = 2 x LeJEPA-L std; frozen has std 0):

| (test) | Cars `maskcon_new` | CIFAR-100 | Living-17 | Entity-30 |
|---|---|---|---|---|
| R2 ACC K-hat: LeJEPA-L / frozen L | 0.727 ± 0.012 / 0.711 | 0.773 ± 0.018 / 0.774 | 0.607 ± 0.063 / 0.763 | 0.730 ± 0.017 / 0.812 |
| difference (bar), primary | +0.016 (0.024) level | -0.001 (0.036) level | **-0.156 (0.126) below** | **-0.082 (0.034) below** |
| ACC oracle K: LeJEPA-L / frozen L | 0.770 ± 0.016 / 0.800 | **0.904 ± 0.002** / 0.892 | 0.857 ± 0.005 / 0.877 | 0.879 ± 0.005 / 0.883 |
| difference (bar) | -0.030 (0.032) level | **+0.012 (0.004) gain** | **-0.020 (0.010) below** | -0.004 (0.010) level |
| R2 K err: LeJEPA-L / frozen L | 5.1 / 5.4 | 2.6 / 1.7 | 12.0 / 3.9 | 5.2 / 2.3 |
| ARI boot: LeJEPA-L / frozen L | 0.845 / 0.874 | 0.916 / 0.891 | 0.849 / 0.920 | 0.888 / 0.907 |
| probe coarse: LeJEPA-L / frozen L | 0.970 / 0.973 | 0.976 / 0.966 | 0.991 / 0.991 | 0.968 / 0.965 |

**Step 2, ksub pooled `a2f` on LeJEPA-L (seed 0) against the same on frozen DINOv3-L:**

| (test) | Cars `maskcon_new` | CIFAR-100 | Living-17 | Entity-30 |
|---|---|---|---|---|
| `a2f` ACC own: on LeJEPA-L / on DINOv3-L | 0.799 ± 0.018 / 0.816 ± 0.014 | 0.838 ± 0.001 / 0.838 ± 0.002 | 0.779 ± 0.008 / 0.876 ± 0.008 | 0.755 ± 0.011 / 0.884 ± 0.020 |
| difference (bar), primary | -0.017 (0.036) level | +0.000 (0.004) level | **-0.097 (0.016) below** | **-0.129 (0.040) below** |
| `frozen` ACC own: LeJEPA-L / DINOv3-L | 0.760 / 0.790 | 0.828 / 0.826 | 0.783 / 0.862 | 0.759 / 0.884 |
| pooled K err: LeJEPA-L / DINOv3-L | 2.42 / 0.75 | 1.00 / 1.00 | 1.00 / 0.00 | 3.57 / 0.61 |
| `a2f` ACC oracle K: LeJEPA-L / DINOv3-L | 0.814 / 0.834 | 0.913 / 0.909 | 0.853 / 0.878 | 0.875 / 0.905 |
| `a2f` R2 ACC K-hat: LeJEPA-L / DINOv3-L | 0.755 / 0.754 | 0.855 / 0.875 | 0.834 / 0.856 | 0.869 / 0.896 |

- **Step 1, as expected on the primary:** level on Cars and CIFAR-100, below on Living-17 and Entity-30. LeJEPA-L never beats frozen
  DINOv3-L on R2 ACC K-hat. On known K, CIFAR-100 is the one gain (+0.012, with a very small seed std); this was not expected in the spec.
- **What LeJEPA changes is the K signal more than the partition.** At oracle K LeJEPA-L is within 0.03 of frozen L on all four. Its
  silhouette K-hat is much worse on BREEDS (R2 K err 12.0 vs 3.9 on Living-17, 5.2 vs 2.3 on Entity-30), and that is where R2 ACC K-hat falls.
- **Step 2: ksub does not gain from LeJEPA-L features.** Level on Cars and CIFAR-100, below on Living-17 (-0.097) and Entity-30 (-0.129).
  Most of the BREEDS drop is the pooled K-hat: K err rises from 0.00 / 0.61 to 1.00 / 3.57, and the k-means-only `frozen` arm drops as much as
  `a2f`. At oracle K the drop is smaller (-0.025 / -0.030). There is no case of a step-2 gain without a step-1 gain.
- **For the paper:** LeJEPA on DINOv3-L, with the same backbone and seeds as ksub, does not beat frozen DINOv3-L, and it is not a better
  feature source for ksub. Frozen DINOv3-L stays ksub's backbone. Caveats: 2-view controlled recipe, not the paper's multi-crop one; ksub
  settings chosen on DINOv3-L; step 2 uses one LeJEPA seed.
