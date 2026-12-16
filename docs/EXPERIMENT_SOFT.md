# Soft clustering in ksub (spec, 16 Dec 2026, written before any run; M1 done)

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
| M3 | Does it help inside ksub? | only if M2 passes |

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

## M3: the mixture inside ksub (only if M2 passes)
Cars `maskcon_new`, the final configuration (`tau0025`) with one change: the k-means refresh becomes the M2 mixture on z.
- Initial prototypes: the mixture on f. Each epoch: the mixture on z, starting from the current prototypes instead of from scratch (`movmf_anneal`: full
  schedule). Prototypes are the r-weighted means of z in the full space; S_g is reset from the same r.
- Batch updates as M1 decides; loss, tau_a and batch unchanged. Final labels: argmax of the mixture fitted on train z, as in M2.
- **Val rule:** to test if ACC own beats `tau0025` (0.824 ± 0.010) by more than 2 x the larger seed std and the M2 bootstrap CI is above 0.
- **Test, once,** primary ACC own, against ksub known K (0.813 ± 0.011), frozen k-means (0.792 ± 0.002), the M2 mixture on frozen f, and
  frozen DINOv3-L + diffusion maps (0.829 ± 0.001). The last is the bar for a claim: below it, a training-free method is still better.
- Cars make next, with unchanged settings, as the planned confirmation; the other benchmarks and unknown K need their own spec.

## Risks, stated in advance
- **Twins that overlap stay confused.** They get weights near 50/50, but the final label is still a guess.
- EM can get stuck like k-means; only `movmf_anneal` tries to address this, and its centres may stay merged (hence "components in use").
- The background share may be about 0 in 50 dimensions; `movmf_bg` then equals `movmf`.
- The test failures on Cars motivated this experiment, so a Cars test gain needs confirmation on make before it is claimed as general.

## Planned code (minimal)
- M1 (written): `mass_update`, `prototype_totals` in `lsgen/methods/repr/ksub/model.py`; `update: mass` per method in `scripts/train_ksub.py`. Without it,
  training is unchanged.
- `lsgen/eval/clustering.py`: the mixture. `scripts/compare_clusterings.py` + `configs/soft_<dataset>.yaml`: M2 (reads fine labels for evaluation and the
  diagnostic arms only, so it joins the allow list of `tests/test_no_fine_labels.py`).
- Tests on synthetic data: M1 in `tests/test_ksub.py` (a prototype without members does not move, the step grows with the batch weight); M2: EM never lowers the
  likelihood and recovers separated groups of unequal size; the background takes the outliers.
- Slurm: `slurm/train_ksub.sh` (M1, M3) and one CPU script for M2.
