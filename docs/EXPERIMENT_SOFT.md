# Soft clustering in ksub (spec, 16 Dec 2026, written before any run; M3 redefined before it ran; all done)

Question: on Cars, ksub loses most of its accuracy in the clustering, even with the true K. Does a probabilistic (soft) clustering, with a prototype
update weighted by how much each image really belongs to the subclass, recover part of it?

**Why Cars.** Supervised fine probe on frozen DINOv3-L minus ksub with known K (ACC own, test): 0.166 on make, 0.137 on `maskcon_new`, but only
0.04-0.06 on CIFAR-100, Living-17 and Entity-30. On `maskcon_new`, 45% of ksub's wrong images come from badly placed clusters (a subclass split in two,
or left without a cluster); on CIFAR-100 it is about 5%.

**Scope.** Known K (uses K) throughout, DINOv3-L, seeds 0-2, every choice on val. This does not address the K estimate, which is the main problem on
CIFAR-100. Conflicting images are excluded everywhere (Cars `maskcon_new` 211, make 154, CIFAR-100 90, Living-17 1,215, Entity-30 1,312).

## What ksub does now
- r_ig = softmax_g cos(z_i, mu_g) / tau_a: soft in form, but at the Cars setting (tau_a 0.025) almost hard (entropy / log K_c 0.01-0.02).
- Softer alone fails: tau_a 0.10 makes r uniform and ACC oracle K drops to 0.529 (val; 0.834 at 0.025).
- On Cars the prototypes are also reset every epoch by k-means on z, which is hard and starts from scratch.
- **Suspected flaw:** `ema_update` divides by the prototype's batch weight, so each prototype takes the same 1% step whether 10 images or almost none
  belong to it. Sedan has 50 prototypes and 32 images per batch: at least 18 have no image of their own, yet move towards other subclasses' images.
  This would explain why prototypes drift on Cars at batch 256, but not at batch 1024 or on CIFAR-100 (docs/EXPERIMENT_KSUB.md, "Prototype staleness").

## Milestones (stop and report after each)
Everything runs on Cars `maskcon_new` first (decided 16 Dec 2026): ksub's Cars settings were tuned there and the drift was measured there.

| | question | cost |
|---|---|---|
| M1 | Is the drift caused by the update? | 2 arms x 3 seeds of ksub on Cars |
| M2 | Does a soft mixture beat k-means on frozen features, and can better clustering help at all? | no training, CPU |
| M3 | Does it help inside ksub? | 3 arms x 3 seeds of ksub on Cars (M2 failed; run at the user's request) |

## M1: prototype update weighted by membership
A running total per prototype instead of a normalised mean (`update: mass`, `mass_update`):
```
S_g <- m S_g + (1 - m) sum_i r_ig z_i
mu_g = S_g / |S_g|
```
- Only classes in the batch are updated. A prototype with no members in the batch stays where it is; one with many confident members moves more.
- **Start, and after each k-means refresh** (`prototype_totals`): S_g = the sum of the train z nearest to prototype g, scaled to the number of images a batch
  holds of the class. An average prototype then moves about as fast as today, so only the weighting changes. m = 0.99 as now.

Arms on Cars `maskcon_new`, everything else as the reference run:

| arm | refresh | tau_a | reference (existing run) | reference on val: ACC oracle K / ACC own |
|---|---|---|---|---|
| `mass` | none | 0.05 | `ema099` | 0.683 ± 0.010 / 0.630 ± 0.011 |
| `mass_refresh` | k-means every epoch | 0.025 | `tau0025` (the final Cars configuration) | 0.834 ± 0.013 / 0.824 ± 0.010 |

Also for reading: `refresh1` (refresh, tau_a 0.05) 0.816 ± 0.003 / 0.831 ± 0.006; frozen 0.810 / 0.818. Train ARI of the prototypes against a fresh k-means at
epoch 100 (Sedan / SUV): `ema099` 0.38 / 0.43, `refresh1` 0.99 / 0.97.

**Rules, fixed now.**
1. The flaw matters if `mass` beats `ema099` by more than 2 x the larger seed std on both ACC oracle K and the mean Sedan / SUV ARI at epoch 100. It is
   the main cause of the drift if ACC oracle K also reaches 0.750, half of the gap to `refresh1`. Otherwise the drift has another cause.
2. The new update is kept for M3 unless `mass_refresh` is below `tau0025` on ACC own by more than 2 x the larger seed std.
3. An improvement of the final configuration is claimed only if `mass_refresh` beats `tau0025` on ACC own by more than that bar. A small effect is
   expected: with the refresh, the prototypes already match a fresh k-means by epoch 100.

```
python -m pytest -q tests/test_ksub.py
CONFIG=configs/ksub_maskcon_new_mass.yaml METHODS=mass sbatch slurm/train_ksub.sh          # and METHODS=mass_refresh
CONFIG=configs/eval_repr_ksub_maskcon_new_mass_val.yaml sbatch -p cpu --gres=none slurm/eval_representation.sh   # after both
python scripts/summarize_ksub.py --config configs/ksub_maskcon_new_mass.yaml               # reports/ksub_maskcon_new_mass_val/summary.md
```
ARI per epoch: `<derived_root>/ksub_ari/ksub_{mass,mass_refresh}_bodytype_new_large_refresh_s<seed>.csv`.

### M1 result (16 Dec 2026, val, uses K, 211 conflicting images excluded; reports/ksub_maskcon_new_mass_val/)

| run | ACC oracle K | ACC own | ARI with a fresh k-means, epoch 100: Sedan / SUV / mean of the two |
|---|---|---|---|
| frozen | 0.810 ± 0.000 | 0.818 ± 0.002 | - |
| `ema099` | 0.683 ± 0.010 | 0.630 ± 0.011 | 0.38 / 0.43 / 0.404 ± 0.007 |
| `mass` | 0.784 ± 0.011 | 0.787 ± 0.009 | 0.64 / 0.82 / 0.729 ± 0.028 |
| `refresh1` | 0.816 ± 0.003 | 0.831 ± 0.006 | 0.99 / 0.97 / 0.980 ± 0.026 |
| `tau0025` | 0.834 ± 0.013 | 0.824 ± 0.010 | 1.00 / 1.00 / 0.999 ± 0.001 |
| `mass_refresh` | 0.825 ± 0.013 | 0.829 ± 0.011 | 0.95 / 1.00 / 0.973 ± 0.045 |

1. **The update is the main cause of the drift** by the rule: `mass` beats `ema099` by 0.101 in ACC oracle K (bar 0.022) and 0.325 in ARI (bar 0.055),
   and reaches 0.750. Part of the drift remains, and `mass` stays below frozen k-means, so the weighted update does not replace the refresh.
   Wagon gets worse (ARI 1.00 -> 0.88).
2. **The new update is kept for M3:** `mass_refresh` is not below `tau0025` (ACC own +0.005).
3. **No improvement of the final configuration is claimed:** +0.005 is within the bar (0.022), and ACC oracle K is 0.009 lower.

## M2: soft mixture on frozen features
Frozen f, K_c given, fitted on train and scored on val: Cars `maskcon_new` first; make, CIFAR-100, Living-17 and Entity-30 only if an arm passes there.

**Model, per coarse class.** x = f projected on the class's top-50 PCs (PCA fitted on train) and re-normalised to unit length. A von Mises-Fisher
mixture, i.e. Gaussian-like groups on the sphere, fitted by EM:
```
E: r_ig ∝ pi_g exp(kappa x_i . mu_g)
M: S_g = sum_i r_ig x_i ;  mu_g = S_g / |S_g| ;  pi_g = sum_i r_ig / n
   R = sum_g |S_g| / n ;  kappa = R (d - R^2) / (1 - R^2)           (Banerjee et al., JMLR 2005)
```
- One kappa per coarse class, not per subclass: about 40 train images per subclass on Cars are too few for a stable per-subclass value.
- The kappa formula is an approximation; 3 Newton steps (Sra 2012) make it exact, so that EM cannot lower the likelihood. With the background,
  R divides by the weight of the subclasses instead of n.
- PCA-50 because in 1,024 dimensions the fitted kappa is likely so large that r becomes hard again.
- EM stops when the mean log-likelihood changes by less than 1e-6, or after 200 steps.

| arm | what it is |
|---|---|
| `kmeans` | reference: ksub's current k-means on the full f |
| `kmeans_pca` | reference: k-means on x, so that a gain from the space is not credited to softness |
| `movmf` | the mixture, started from `kmeans_pca` |
| `movmf_bg` | plus a uniform background component (weight fitted, starts at 0.05): images that fit no subclass move no prototype |
| `movmf_anneal` | starts soft and hardens: centres start at the class mean plus noise; kappa rises geometrically in 20 stages (10 EM steps each) from the value for one group to `movmf`'s; then EM as above |
| `centroid_true`, `kmeans_true`, `movmf_true` | **diagnostic, uses fine labels, never a method:** true train subclass means on x as they are, and as the start of k-means and of the mixture |

**Known before the run (16 Dec 2026, synthetic data only):** `movmf_anneal` leaves centres merged even on well-separated groups: ACC 0.77 on 6 groups and
0.81 on 20, where a single random k-means start gets 0.97 and 0.87. Slower schedules and other noise levels did not fix it reliably. The arm stays as
specified; it is expected to lose, and then it says nothing about softness.

Labels: argmax_g r_ig over the subclasses (never the background). Reported per dataset: val ACC own (mean ± std), the shares of wrong images without a
cluster / in a surplus cluster / in another subclass's cluster, entropy / log K_c, number of components in use, background share, and the objective
(k-means: within-cluster sum of squares; mixture: log-likelihood).

**What the diagnostic arms tell us** ("higher" = ACC own more than 0.03 above the same algorithm without the true start):

| from the true means | objective vs the normal start | meaning |
|---|---|---|
| ACC higher | better | the search gets stuck: annealing or better starts can help |
| ACC higher | worse | the algorithm prefers a wrong partition: its objective does not fit this embedding |
| ACC not higher | any | the subclasses overlap in the embedding: the representation has to change, not the clustering |

**Rule, fixed now.** Seed std on frozen features is near 0 and Cars val is small (803 images), so differences are judged by a paired bootstrap over val
images (1,000 resamples within coarse class, seeds averaged; 95% CI of the macro difference).
- Candidate: the mixture arm with the highest ACC own on Cars `maskcon_new`; within 0.005, the simpler one (`movmf`, `movmf_bg`, `movmf_anneal`).
- It goes to M3 if its CI against `kmeans` and against `kmeans_pca` is above 0 on Cars `maskcon_new`, and its CI against `kmeans` is not entirely below 0
  on any other scheme. Otherwise stop: soft clustering does not fix Cars, and the table above says what to try instead.
- If entropy / log K_c is below 0.02, the fitted mixture is hard in practice; this is reported, and kappa is not tuned to make it softer.

### M2 result (16 Dec 2026, Cars `maskcon_new` val, uses K, 211 conflicting images excluded; reports/soft_maskcon_new_val/)

| arm | ACC own | no cluster / surplus / other's cluster | objective (train) | entropy / log K_c |
|---|---|---|---|---|
| `kmeans` | 0.818 ± 0.002 | 0.079 / 0.040 / 0.063 | (on f) | - |
| `kmeans_pca` | 0.823 ± 0.005 | 0.079 / 0.037 / 0.061 | inertia 227.2 | - |
| `movmf` | 0.823 ± 0.003 | 0.080 / 0.037 / 0.060 | log-lik. 54.69 | 0.000 |
| `movmf_bg` | 0.825 ± 0.005 | 0.079 / 0.036 / 0.060 | (background) | 0.001 |
| `movmf_anneal` | 0.696 ± 0.020 | 0.187 / 0.060 / 0.057 | log-lik. 49.74 | 0.002 |
| `centroid_true` (diagnostic) | 0.915 | 0.015 / 0.014 / 0.056 | - | - |
| `kmeans_true` (diagnostic) | 0.870 | 0.036 / 0.024 / 0.070 | inertia 234.3 | - |
| `movmf_true` (diagnostic) | 0.866 ± 0.001 | 0.036 / 0.037 / 0.061 | log-lik. 54.27 | 0.001 |

1. **M2 fails; M3 is not run.** Candidate `movmf` (`movmf_bg` is within 0.005): +0.006 [-0.004, 0.014] against `kmeans`, 0.000 [-0.002, 0.002] against
   `kmeans_pca`.
2. **The fitted mixture is hard in practice** (entropy / log K_c far below 0.02; kappa about 157), so it is nearly k-means. As decided, kappa is not tuned.
3. **The objective prefers a wrong partition** (second row of the table above): from the true means ACC is 0.047 (k-means) and 0.043 (mixture) higher,
   but the objective is worse. Better starts or a longer search on the same objective would therefore not help.
4. **There is room in the embedding:** the true means give 0.915, with few split or missing subclasses; even from there, k-means moves away to 0.870.
- `movmf_anneal` lost, as expected from the synthetic check. Its bootstrap interval does not contain the point estimate (-0.122, CI -0.111 to -0.071):
  re-matching clusters on resamples with duplicated images favours poor partitions. The CIs of the near-identical arms are much less affected.

## M3: does soft clustering during training improve the embedding? (known K)
M2's rule said to stop here. Run anyway at the user's request (16 Dec 2026): M2 tested frozen features only, not what soft prototypes do to the embedding
they train. This section replaces the original M3 plan and was written before any run.

Cars `maskcon_new`, known K, seeds 0-2, val. Every arm is `mass_refresh` with one change: the prototypes come from the soft mixture instead of
k-means, **both at the start (on f) and at every epoch's refresh (on z)**. `soft_prototypes`: r = the M2 mixture on the class's PCA-50, started from
k-means; mu_g = the normalised r-weighted mean of z in the full space; S_g of the batch update starts from the same r.

| arm | softness |
|---|---|
| `mass_refresh` (existing runs) | none: hard k-means |
| `soft1` | the fitted mixture; nearly hard on f (M2: entropy / log K_c < 0.001), so on its own not a test of softness |
| `soft4`, `soft8` | EM continued with kappa fixed at the fitted value / 4 and / 8: images between subclasses are shared |

- Changed from the original plan: each refresh starts from k-means, not from the current prototypes, so that only the softness differs from the
  reference; the final labels stay argmax_g cos(z, mu_g), as in every ksub run.
- Not changed: the batch assignment in the loss stays at tau_a 0.025. Softening that one failed before (tau_a 0.10: ACC oracle K 0.529).
- Logged at every refresh: entropy / log K_c of r, and the share of images with max r below 0.9. An arm whose entropy stays below 0.02 was not soft.

**Rules, fixed now.** Bar: 2 x the larger seed std, against `mass_refresh`.
1. **Embedding** (the question): better if ACC oracle K (fresh k-means on z; reference 0.825 ± 0.013) is above the bar, worse if below it, otherwise
   no difference. Recall@1 (0.833 ± 0.005) and the fine probe (0.943 ± 0.006) are read the same way, as support only.
2. **Clusters:** the same for ACC own (0.829 ± 0.011).
3. Three arms are tried on 803 val images, so a win is a candidate only: it needs the same win on Cars make (val, unchanged settings) before test.

```
CONFIG=configs/ksub_maskcon_new_soft.yaml METHODS=soft1 sbatch slurm/train_ksub.sh        # and soft4, soft8
CONFIG=configs/eval_repr_ksub_maskcon_new_soft_val.yaml sbatch slurm/eval_representation.sh   # after all three
# copy the folders of the references from reports/ksub_maskcon_new_mass_val/, then
python scripts/summarize_ksub.py --config configs/ksub_maskcon_new_soft.yaml              # reports/ksub_maskcon_new_soft_val/summary.md
```

### M3 result (16 Dec 2026, val, 3 seeds; 211 conflicting images excluded)
`reports/ksub_maskcon_new_soft_val/summary.md`. Softness: mean over all refreshes and seeds (0 = hard, 1 = uniform).

| run | ACC oracle K | ACC own | Recall@1 | fine probe | entropy / log K_c (highest) | images with max r < 0.9 |
|---|---|---|---|---|---|---|
| frozen | 0.810 | 0.818 ± 0.002 | 0.846 | 0.951 | - | - |
| `mass_refresh` (reference) | 0.825 ± 0.013 | 0.829 ± 0.011 | 0.833 ± 0.005 | 0.943 ± 0.006 | hard | 0 |
| `soft1` | 0.834 ± 0.006 | 0.847 ± 0.006 | 0.832 ± 0.010 | 0.939 ± 0.001 | 0.0002 (0.0007) | 0.04% |
| `soft4` | 0.821 ± 0.007 | 0.840 ± 0.006 | 0.837 ± 0.011 | 0.941 ± 0.003 | 0.0021 (0.0050) | 0.8% |
| `soft8` | 0.835 ± 0.008 | 0.844 ± 0.007 | 0.833 ± 0.004 | 0.937 ± 0.004 | 0.0069 (0.0170) | 2.8% |

1. **Embedding: no difference.** ACC oracle K +0.010 / -0.004 / +0.010 (bar 0.025). Recall@1 and the fine probe do not differ either.
2. **Clusters: no difference.** ACC own +0.018 / +0.011 / +0.015 (bar 0.022): all three are higher, none passes. The gain does not grow with softness
   (`soft1`, practically hard, has the largest), so it is not evidence for sharing images.
3. **No candidate, so no run on make and no test run.**
4. **No arm was soft** by the definition above: entropy / log K_c stayed below 0.02 at every refresh. M3 therefore shows that replacing k-means with
   this nearly hard mixture does not change the embedding; it does not show what real sharing between subclasses would do.

## M3b: arms that are really soft, and the full R1-R5 picture (written 17 Dec 2026, before the runs)
Approved by the user (17 Dec 2026). Two more arms, `soft16` and `soft32`: exactly M3 with kappa / 16 and / 32. 3 seeds, val.

Label-free check on the frozen train features (seed 0): centres are distinct below cosine 0.999.

| | `soft8` | `soft16` | `soft32` |
|---|---|---|---|
| entropy / log K_c | 0.016 | 0.084 | 0.426 |
| images with max r < 0.9 | 5% | 22% | 98% |
| distinct centres (of 196) | 196 | 193 | 162 |

So `soft16` is the test of sharing; `soft32` is the upper limit, where subclasses start to merge, and is expected to be worse.

**Rules, fixed now.**
1. The M3 rules are unchanged (bar 2 x the larger seed std against `mass_refresh`; ACC oracle K decides, ACC own for the clusters). Five arms have now been
   tried on the same 803 images, so a win is a candidate only and needs Cars make (val). An arm counts as soft if its mean entropy / log K_c is 0.02 or more.
2. **Full picture:** every R1-R5 column of the summary for frozen DINOv3-L, ksub (`tau0025`), `mass_refresh` and all five arms, each compared with frozen
   and with ksub by the same bar. Descriptive only: with about 14 metrics per arm some will pass by chance, so none of them can select an arm.

```
CONFIG=configs/ksub_maskcon_new_soft.yaml METHODS=soft16 sbatch slurm/train_ksub.sh           # and soft32
CONFIG=configs/eval_repr_ksub_maskcon_new_soft_m3b_val.yaml sbatch slurm/eval_representation.sh   # after both
python scripts/summarize_ksub.py --config configs/ksub_maskcon_new_soft.yaml
```

### M3b result (17 Dec 2026, val, 3 seeds; 211 conflicting images excluded)
Softness over all refreshes and seeds: `soft16` mean 0.035 (0.086 at the start, never below 0.024; 12% of images shared), `soft32` mean 0.255 (0.43 at the
start; 78% shared). Both count as soft.

Means over seeds (std in `reports/ksub_maskcon_new_soft_val/summary.md`). D / K: differs from DINOv3-L / from ksub by more than the bar.

| metric | better | DINOv3-L | ksub (`tau0025`) | `mass_refresh` | `soft1` | `soft4` | `soft8` | `soft16` | `soft32` |
|---|---|---|---|---|---|---|---|---|---|
| R1 kNN coarse | higher | 0.954 | 0.962 | 0.963 D | 0.963 D | 0.961 D | 0.963 | 0.967 D | 0.967 D |
| R1 coarse probe | higher | 0.974 K | 0.958 D | 0.961 D | 0.958 D | 0.964 | 0.953 D | 0.960 | 0.970 |
| R2 Recall@1 | higher | 0.846 | 0.830 | 0.833 D | 0.832 | 0.837 | 0.833 D | 0.827 D | 0.760 D K |
| R2 fine probe | higher | 0.951 K | 0.944 D | 0.943 | 0.939 D | 0.941 D | 0.937 D | 0.940 D | 0.938 |
| R2 ACC oracle K | higher | 0.810 | 0.834 | 0.825 | 0.834 D | 0.821 | 0.835 D | 0.825 D | 0.734 D K |
| R2 NMI oracle K | higher | 0.910 | 0.914 | 0.912 | 0.917 D | 0.910 | 0.918 D | 0.911 | 0.876 D K |
| R2 ACC K-hat | higher | 0.686 K | 0.741 D | 0.721 | 0.743 D | 0.728 D | 0.741 D | 0.731 D | 0.613 D K |
| R2 NMI K-hat | higher | 0.868 K | 0.894 D | 0.888 D | 0.898 D | 0.890 D | 0.896 D | 0.891 D | 0.860 K |
| R3 d0/d1 | lower | 0.409 K | 0.480 D | 0.480 D | 0.473 D K | 0.474 D K | 0.475 D | 0.477 D | 0.504 D K |
| R3 d1/d2 | lower | 0.880 K | 0.940 D | 0.939 D | 0.941 D | 0.941 D | 0.940 D | 0.936 D K | 0.909 D K |
| R4 var ratio | lower | 0.421 K | 0.491 D | 0.492 D | 0.485 D K | 0.486 D K | 0.487 D | 0.488 D | 0.514 D K |
| R5 ARI boot | higher | 0.772 K | 0.792 D | 0.794 D | 0.801 D | 0.795 D | 0.795 D | 0.786 | 0.694 D K |
| ACC own | higher | 0.818 | 0.824 | 0.829 | 0.847 D K | 0.840 D | 0.844 D | 0.831 D | 0.723 D K |

1. **`soft16`, the test of sharing: no difference.** Against `mass_refresh`: ACC oracle K 0.000 (bar 0.025), ACC own +0.002 (bar 0.022), and no other R1-R5
   metric passes either.
2. **`soft32`, the upper limit: clearly worse.** ACC oracle K -0.090, ACC own -0.106, Recall@1 -0.073, ARI boot -0.100: merged subclasses damage the embedding.
3. **Answer to M3's question:** with known K on Cars `maskcon_new`, prototypes updated from soft assignments, at the start and at every epoch, do not improve
   the embedding. Little or moderate sharing changes nothing; strong sharing hurts. No candidate, so no run on make and no test run.
4. **Full picture:** `soft1` to `soft16` keep ksub's trade against DINOv3-L: clusters easier to recover, especially with an estimated K, but lower Recall@1 and
   fine probe, and subclasses less tight relative to their class (R3, R4). Against ksub only small or isolated differences pass; the one on clusters is ACC own of
   `soft1`, which is practically hard.
- Limits: one dataset, 803 val images, one way of softening (kappa / T, the batch assignment in the loss unchanged). The bar covers training seeds only, and
  DINOv3-L has no seed spread on R1-R5, so small differences marked D are weaker evidence than they look.

## Risks, stated in advance
- **Twins that overlap stay confused.** They get weights near 50/50, but the final label is still a guess.
- EM can get stuck like k-means; only `movmf_anneal` tries to address this, and its centres may stay merged (hence "components in use").
- The background share may be about 0 in 50 dimensions; `movmf_bg` then equals `movmf`.
- The test failures on Cars motivated this experiment, so a Cars test gain needs confirmation on make before it is claimed as general.

## Planned code (minimal)
- M1 (written): `mass_update`, `prototype_totals` in `lsgen/methods/repr/ksub/model.py`; `update: mass` per method in `scripts/train_ksub.py`. Without it,
  training is unchanged.
- M2 (written): `lsgen/eval/clustering.py`: the mixture; `error_shares` in `lsgen/eval/representation.py`: where the wrong images are. `scripts/compare_clusterings.py` + `configs/soft_<dataset>.yaml`: M2 (reads fine labels for evaluation and the
  diagnostic arms only, so it joins the allow list of `tests/test_no_fine_labels.py`).
- Tests on synthetic data: M1 in `tests/test_ksub.py` (a prototype without members does not move, the step grows with the batch weight); M2: EM never lowers the
  likelihood and recovers separated groups of unequal size; the background takes the outliers.
- Slurm: `slurm/train_ksub.sh` (M1, M3) and `slurm/compare_clusterings.sh` (M2, CPU):
```
CONFIG=configs/soft_maskcon_new.yaml sbatch slurm/compare_clusterings.sh      # reports/soft_maskcon_new_val/summary.md
```
