# Exemplar similarity instead of subclasses (no K in training)

Idea (11 Dec 2026). Frozen DINOv3 is right locally (Cars `maskcon_new` Recall@1 0.935) but clusters worse (ACC 0.800 with true K, 0.660 with K-hat),
and only 66% of an image's same-subclass images are among its 30 nearest (docs/EXPERIMENT_PATCHMATCH.md). So instead of assigning images to
subclasses, work with a similarity between images, as exemplar models of categorisation do (GCM: Nosofsky 2011). GCM itself needs category
labels; here only the coarse label is used (it selects the images that are compared), and K is never needed.
With equal attention, a GCM kernel on DINO ranks images as cosine does, so the question is whether *chaining* similarity through
neighbours does better. Conflicting images (Cars `maskcon_new` 211, CIFAR-100 90) are left out of every run (`load_split`).

## Milestones (stop and report after each)
- **M0 Gate** (below): training-free.
- **M1 DeepDPM baseline**: a published method that learns K (Ronen et al., CVPR 2022), per coarse class on frozen DINOv3-L, against k-means
  with K-hat. A baseline for the K-learning question, run whatever M0 gives.
- **M2 Exemplar ksub** (only if M0 passes): ksub's within-class loss with the chained similarity as pair weights instead of the prototypes' r_i . r_j.
- **M3 Exemplar-conditioned generation** (use case B): given a support set S, draw train exemplars of its coarse class with
  p(j | S) proportional to (sum_{s in S} sim(s, j))^gamma and condition the DiT on their embeddings. sim = chained if M0 passes, else cosine.

Order (11 Dec 2026): M2 before M1. M1-M3 get their own spec here, with rules fixed, before they run.

## M0: gate
`sbatch slurm/exemplar_gate.sh` (`configs/exemplar_gate.yaml`, `scripts/exemplar_gate.py`; CPU). Cars `maskcon_new` and CIFAR-100. Each val image
queries the train images of its coarse class; fine labels only score. Val alone is too small for this (Cars: about 4 images per subclass). Test is not used.

**Similarities** (`lsgen/methods/exemplar.py`), on L2-normalised frozen features:
- `cosine`: the reference.
- `selftuned`: exp(-d^2 / (s_i s_j)), s = distance to the 15th neighbour (a GCM kernel with a sensitivity per image).
- `chain<t>`: enter the class's 15-NN graph (docs/EXPERIMENT_CLUSTERING.md) at the query's 15 nearest images, take t in {1, 2, 4, 8}
  random-walk steps, divide by node degree; images not reached are ordered by cosine.

**Metric** (`lsgen/eval/retrieval.py`): mAP of same-subclass retrieval, macro over coarse classes, 95% CI from 1000 resamples of the queries within
class; also p@5 and recall@30. New metric, so two checks come first: `random` scores must fall to chance, and `cosine` must order
the encoders as R2 does (DINOv3-L >= DINOv3-B > CLIP-L). If either fails, the gate is not read.

**Rule, fixed before any run** (DINOv3-L): t is the one with the highest mAP gain over `cosine` on Cars. Go if that gain is >= 0.02 with its CI above 0,
and the same t does not lower mAP on CIFAR-100 (gain >= 0). Otherwise stop: no M2, and M3 uses cosine. `selftuned` is reported only.

Limits, known in advance: t is picked on the Cars val queries that also test it (4 options); subclasses DINO itself confuses cannot be separated by chaining.

**Result (11 Dec 2026; job 502198, git `8ef1f71`-dirty): go, t = 8.** `reports/exemplar_gate_maskcon_new_val/`, `reports/cifar100/exemplar_gate_val/`.
803 / 4,995 val queries; conflicting images excluded. DINOv3-L, macro:

| | Cars mAP | p@5 | recall@30 | CIFAR-100 mAP | p@5 |
|---|---|---|---|---|---|
| random | 0.068 | 0.049 | 0.047 | 0.203 | 0.202 |
| cosine | 0.800 | 0.902 | 0.647 | 0.765 | **0.927** |
| selftuned | 0.800 | **0.908** | 0.636 | 0.706 | 0.916 |
| chain1 | 0.816 | 0.890 | 0.662 | 0.754 | 0.908 |
| chain2 | 0.843 | 0.894 | 0.672 | 0.765 | 0.918 |
| chain4 | 0.855 | 0.890 | 0.680 | 0.814 | 0.921 |
| **chain8** | **0.858** | 0.879 | **0.683** | **0.851** | 0.922 |
| chain8 gain in mAP (95% CI) | +0.058 [0.050, 0.066] | | | +0.086 [0.083, 0.089] | |

- **Checks pass:** random is at chance, and cosine orders the encoders as R2 does (Cars mAP L 0.800 > B 0.704 > CLIP-L 0.533; CIFAR-100 0.765 / 0.680 / 0.471).
- **The gain is broad:** positive in 7 of 8 body types with a CI above 0 (Wagon +0.002, 24 queries), and in 19 of 20 superclasses
  (fruit_and_vegetables -0.010). It includes the classes whose K-hat is too low: Cab +0.099, trees +0.139, food_containers +0.111, small_mammals +0.109.
- **It trades the nearest neighbours for reach:** p@5 falls slightly (Cars -0.023, CIFAR-100 -0.005). Chaining finds more of the subclass, not better nearest neighbours.
- `selftuned`, the GCM kernel without chaining, does not help (0.000 Cars, -0.059 CIFAR-100).
- t = 8 is the longest chain tried, so the best t may be longer. t stays 8: the grid was fixed in advance.
- Not shown: that training on this similarity improves z. Diffusion-map clustering already uses chaining and beats k-means only in some settings.

## M2: exemplar ksub (spec, 11 Dec 2026, before any code or run)
Does training on the chained similarity give a better embedding z, with no K anywhere in training? Run before M1. Val only; DINOv3-L, seeds 0-2, Cars
`maskcon_new` and CIFAR-100. Conflicting images excluded (211 / 90).

**Method.** ksub without prototypes: same head, batches, optimiser, temperatures and loss weights (L_coarse 0.1, L_sub 1, L_var 1) as the `a2f` runs. Changes:
- **Pair weights.** w_ij = r_i . r_j becomes the chained similarity (P^9 D^-1)_ij on the class's frozen train features, 15-NN graph, computed once. Nine steps
  from the image itself = the gate's entry hop plus t = 8. Used as `sub_loss` uses w: pairs of one coarse class, rows normalised over the batch.
- **L_var.** ksub's floor per (class, prototype) group becomes one per anchor: the same trace-covariance ratio, weighted by the anchor's row w_i.
- No K-hat, prototypes, EMA or refresh.

**Arms.** `exemplar` (above); `exemplar_cos`, the ablation without chaining: w_ij = exp(cos(f_i, f_j) / 0.05). References, all existing settings: frozen
DINOv3-L with k-means, frozen + diffusion maps, `a2f`; known-K ksub as the upper reference (uses K).

**Metrics.** Primary: R2 ACC K-hat of z. Secondary: R2 ACC oracle K, R5 ARI boot, R4 var ratio, R1 coarse probe, and the gate's mAP with cosine on z
(reported next to frozen cosine and frozen `chain8`). No "ACC own": the method has no clusters.

**Rule.** `exemplar` goes to test if, on val ACC K-hat, it beats both frozen references by more than twice its seed std on at least one dataset and is not
below either by more than that on the other. Otherwise stop, and use the chained similarity training-free (M3). If `exemplar_cos` is within one seed
std of `exemplar`, chaining is not what helps, and that is reported.

**Notes added before any run.**
- On Cars val the diffusion reference is void: its ACC K-hat is 0.277 (about 100 val images per class are too few for its eigengap), so there the rule
  rests on k-means (0.686). On CIFAR-100 val diffusion is the harder reference (0.799 vs k-means 0.679), and `a2f` has 0.872 ± 0.009. The rule is unchanged.
- L_var skips anchors whose weights amount to fewer than 2 images, (sum w)^2 / sum w^2 < 2 (ksub's bar of 2 images per group).

**Code.** `scripts/train_exemplar.py`, `configs/exemplar_{maskcon_new,cifar100}.yaml`; runs `exemplar_{chain,cos}_large_s<seed>` (`chain` = `exemplar` above).
```
CONFIG=configs/exemplar_maskcon_new.yaml sbatch slurm/train_exemplar.sh                       # and exemplar_cifar100.yaml
CONFIG=configs/eval_repr_exemplar_maskcon_new_val.yaml sbatch slurm/eval_representation.sh    # and ..._cifar100_val.yaml
CONFIG=configs/exemplar_map.yaml sbatch slurm/exemplar_gate.sh                                # mAP of z
```

**Risks, stated in advance.**
- Cars batches hold 32 images per body type, of up to 50 subclasses: many anchors have no true partner in the batch, and row normalisation then puts the
  full weight on a wrong one. Known-K ksub has the same problem; batch 1024 runs exist (docs/EXPERIMENT_KSUB.md).
- The targets are fixed and label-free, so z can at best absorb the chained similarity; if z's mAP stays below frozen `chain8`, training lost some of it.
- Subclasses DINO confuses stay confused; R2 ACC K-hat still estimates K at scoring time, and Cars val is small.

**Result (11 Dec 2026; jobs 502209/502210 training, 502219/502220 R1-R5, 502213 mAP; git `7d5b2bd`-dirty): the rule passes, `exemplar` goes to test.**
`reports/exemplar_maskcon_new_val/`, `reports/cifar100/exemplar_val/`, `reports/{,cifar100/}exemplar_map*_val/` (the verdict line in the map reports repeats
M0). Val, mean ± std of 3 seeds; conflicting images excluded (211 / 90). Frozen, `a2f`: existing reports.

| Cars `maskcon_new` | ACC K-hat | ACC oracle K | NMI K-hat | ARI boot | var ratio | coarse probe | mAP cosine | mAP chain8 |
|---|---|---|---|---|---|---|---|---|
| frozen, k-means | 0.686 | 0.810 | 0.868 | **0.772** | **0.421** | 0.974 | 0.800 | **0.858** |
| `a2f` | 0.691 ± 0.025 | 0.817 ± 0.021 | 0.877 | 0.752 | 0.467 | 0.965 | - | - |
| `exemplar_cos` | 0.732 ± 0.009 | 0.819 ± 0.005 | 0.888 | 0.770 | 0.456 | **0.977** | 0.803 | 0.853 |
| **`exemplar`** | **0.735 ± 0.0004** | **0.846 ± 0.005** | **0.904** | 0.753 | 0.501 | 0.967 | 0.848 | 0.847 |

| CIFAR-100 | ACC K-hat | ACC oracle K | NMI K-hat | ARI boot | var ratio | coarse probe | mAP cosine | mAP chain8 |
|---|---|---|---|---|---|---|---|---|
| frozen, k-means | 0.679 | 0.893 | 0.726 | 0.846 | 0.773 | 0.967 | 0.765 | **0.851** |
| frozen, diffusion maps | 0.799 | 0.867 | - | - | - | - | - | - |
| `a2f` | **0.872 ± 0.009** | 0.894 ± 0.011 | **0.830** | **0.959** | **0.735** | 0.918 | - | - |
| `exemplar_cos` | 0.756 ± 0.008 | **0.908 ± 0.013** | 0.770 | 0.868 | 0.745 | **0.969** | 0.791 | 0.848 |
| **`exemplar`** | 0.797 ± 0.008 | 0.902 ± 0.001 | 0.784 | 0.911 | 0.773 | 0.966 | 0.845 | 0.848 |

- **Rule:** Cars +0.049 over k-means, 2 x std = 0.001 (diffusion void). CIFAR-100: +0.117 over k-means, -0.002 against diffusion, within 2 x std = 0.016.
- **The Cars pass is weak evidence.** Seed std measures only retraining, not which val images there are: the bootstrap intervals overlap
  (frozen [0.683, 0.790], `exemplar` seeds about [0.711, 0.804]), and 0.0004 from 3 seeds is probably luck. The rule should have included image sampling.
- **Training adds nothing over chaining the frozen features.** Cosine on z (0.848 / 0.845) is far above frozen cosine but below frozen `chain8`
  (0.858 / 0.851), and chaining z does not recover it. This is the risk stated above: z absorbs the target, with some loss. On CIFAR-100, training-free
  diffusion maps also match it on ACC K-hat.
- **Is chaining what helps?** CIFAR-100 ACC K-hat: yes (+0.041 over `exemplar_cos`). Cars ACC K-hat: not separable (+0.003; inside `cos`'s std, outside
  `exemplar`'s). Chaining does help Cars at oracle K (+0.028) and mAP on both, but not CIFAR-100 oracle K.
- **Against `a2f`:** Cars +0.044 (a2f std 0.025), CIFAR-100 -0.076. `exemplar` keeps the coarse probe on CIFAR-100 that `a2f` loses (0.966 vs 0.918).
- The last-epoch checkpoint is scored; no selection on val metrics.

**Test, scored once (12 Dec 2026; jobs 502839 / 502840, git `ec28906`).** `exemplar` only (`configs/eval_repr_exemplar_{maskcon_new,cifar100}_test.yaml`,
`reports/exemplar_maskcon_new_test/`, `reports/cifar100/exemplar_test/`); frozen and `a2f` from `reports/{ksub_maskcon_new_a2f_test,cifar100/ksub_a2f_test}/`.
No diffusion-map run on test exists. Conflicting images excluded (211 / 90). Mean ± std of 3 seeds; [ ] = bootstrap 95% CI (mean over seeds).

| test | Cars ACC K-hat | ACC oracle K | NMI | ARI boot | CIFAR-100 ACC K-hat | ACC oracle K | NMI | ARI boot | coarse probe |
|---|---|---|---|---|---|---|---|---|---|
| frozen, k-means | 0.660 [0.641, 0.726] | 0.800 | 0.848 | 0.874 | 0.778 [0.693, 0.777] | 0.892 | 0.764 | 0.891 | 0.966 |
| `a2f` | 0.679 ± 0.046 | 0.810 ± 0.026 | 0.858 | 0.890 | **0.858 ± 0.008** | 0.886 | **0.809** | **0.978** | 0.915 |
| **`exemplar`** | **0.727 ± 0.007** [0.714, 0.761] | **0.830 ± 0.004** | **0.893** | **0.921** | 0.799 ± 0.009 [0.782, 0.821] | **0.901** | 0.781 | 0.940 | **0.967** |

- **Cars: the val result holds.** +0.067 over frozen and +0.048 over `a2f`, with seed std 6x smaller than `a2f`'s; the intervals now barely overlap.
- **CIFAR-100: +0.021 over frozen, -0.059 below `a2f`.** Frozen k-means is much higher on test (0.778) than on val (0.679), so the val gain was partly a weak val reference.
- Without K anywhere in training, `exemplar` is the best label-free (K-hat) encoder on Cars and second to `a2f` on CIFAR-100, keeping the coarse probe that `a2f` loses.

## BREEDS (spec, 12 Dec 2026, before any run)
Does M2 carry over to a third benchmark? BREEDS Living-17 (17 superclasses, K_c = 4) and Entity-30 (30, K_c = 8), DINOv3-L, 224 px centre crops,
seeds 0-2 (docs/DATA_BREEDS.md). Conflicting images excluded (Living-17 val 106 / test 77, Entity-30 val 125 / test 123).
- **Method unchanged, nothing tuned:** `chain` and the ablation `cos` with M2's settings; batch as the unknown-K ksub runs of docs/EXPERIMENT_BREEDS.md
  milestone 3 (every superclass, 12 / 24 images each). Similarities are dense per superclass (about 4.7k / 9.2k train images), hence 96 GB.
- **No val choice:** the method was chosen on Cars and CIFAR-100, so `chain` is scored once on test whatever val shows (as BREEDS milestone 3). Val
  holds `chain` and `cos`; `cos` is not scored on test.
- **Primary:** R2 ACC K-hat on test against frozen DINOv3-L with k-means (Living-17 0.775, Entity-30 0.812) and with diffusion maps (0.804 / 0.783),
  and against `a2f` with K-hat once BREEDS milestone 3 has it. A difference counts above 2 x the larger seed std. Secondary as M2.
- **Expected:** Cars and CIFAR-100 suggest `chain` beats frozen k-means but not `a2f`; BREEDS frozen DINOv3 is already strong (see docs/EXPERIMENT_BREEDS.md caveat).
```
CONFIG=configs/exemplar_breeds_living17.yaml sbatch --mem=96G slurm/train_exemplar.sh                    # and _entity30
CONFIG=configs/eval_repr_exemplar_breeds_living17_val.yaml sbatch slurm/eval_representation.sh         # and _test, and _entity30
```

**BREEDS result (12 Dec 2026; jobs 504154 / 504157 training, 504155-6 / 504158-9 R1-R5, git `280ca95`-dirty).** `reports/breeds_{living17,entity30}/exemplar_{val,test}/`.
Conflicting images excluded. ACC K-hat, mean ± std of 3 seeds; frozen from `ksub_val/` and `ksub_test/`, diffusion from `repr_diffusion/`, `a2f` (K-hat,
stability estimator) from BREEDS milestone 3 (`ksub_khat_test/`; Entity-30 has 2 of 3 seeds at the time of writing).

| ACC K-hat (K-hat) | Living-17 val | Living-17 test | Entity-30 val | Entity-30 test |
|---|---|---|---|---|
| frozen, k-means | 0.761 (5.9) | 0.775 (5.1) | 0.836 (9.4) | 0.812 (10.2) |
| frozen, diffusion maps | - | 0.804 (4.3) | - | 0.783 (10.4) |
| `a2f`, K-hat | - | **0.848 ± 0.010** (4.5) | - | **0.877 ± 0.017** (8.1) |
| `exemplar_cos` | **0.801 ± 0.002** (5.4) | not scored | **0.854 ± 0.007** (9.3) | not scored |
| `exemplar` (`chain`) | 0.755 ± 0.002 (6.3) | 0.786 ± 0.022 (6.0) | 0.802 ± 0.004 (11.1) | 0.832 ± 0.004 (10.1) |

True K_c: 4 (Living-17), 8 (Entity-30). ACC oracle K, test: `exemplar` 0.882 / 0.904, frozen 0.877 / 0.883, `a2f` 0.877 / 0.889.
- **Test:** Living-17 +0.011 over frozen k-means (inside 2 x std = 0.044), below diffusion maps; Entity-30 +0.020 over frozen (> 0.008) and +0.049 over
  diffusion, but -0.045 below `a2f`. So on BREEDS `exemplar` is a modest gain over frozen at best, and `a2f` is clearly better on both subsets.
- **Chaining hurts on BREEDS.** On val `exemplar_cos` beats `exemplar` by 0.046 / 0.052, the reverse of CIFAR-100. `exemplar` over-estimates K
  (6.3 vs 4, 11.1 vs 8) while being better at oracle K: z breaks subclasses into tight pieces.
- **Likely reason (not tested):** the walk length is fixed (9 steps on a 15-NN graph) while subclass size is not: about 40 train images per subclass on
  Cars, 450 on CIFAR-100, 1,200 on BREEDS. On BREEDS the walk covers only part of a subclass, so the target similarity splits it. A walk length
  set by class size (or by the graph's mixing) would be the fix; it was not tried, since the method was fixed before BREEDS.

## Adaptive walk length (spec, 12 Dec 2026, before any run)
On BREEDS the 9-step walk seems too short for subclasses of about 1,200 images (above). Can a walk length chosen per coarse class without
labels fix this, on all four benchmarks? DINOv3-L; conflicting images excluded everywhere.

**Label-free walk length** (`walk_support`, `plateau_steps` in `lsgen/methods/exemplar.py`). For walks of t = 1, 2, ..., 256 steps from 256 random train
images of the class, the reach of the walk = median participation ratio 1 / sum_j p_j^2 of its visit distribution. A walk that has filled a group
of similar images and not yet left it barely reaches further when doubled, so t_c = the t in {1, ..., 128} with the smallest reach(2t) / reach(t),
among t whose reach is at most half the class (beyond that it fills the whole class). Uses train images and the coarse label only; no K, no fine labels.
Close in spirit to Markov stability (Delvenne et al. 2010), which reads communities off the Markov time at which partitions stay stable.

**Step A (training-free, val; `configs/exemplar_walk.yaml`).** The M0 retrieval mAP on all four benchmarks for chain t in {1, ..., 128} and
`chainauto` (t_c per class). Cars and CIFAR-100 chain1-8 must reproduce M0 (a code check). Rule, fixed now:
- `chainauto` is used in step B if its mAP is within 0.01 of the best fixed t on each benchmark and not below chain8 on any.
- Otherwise, if one fixed t is within 0.01 of the best on all four, step B uses it (a val-chosen constant, reported as such).
- Otherwise stop: the walk length is benchmark-specific; report.
mAP is a proxy for what training needs; step B checks the real target.

**Step B (only after A).** Exemplar ksub as M2 with the chosen walk (train_similarity with t + 1 steps per class), seeds 0-2, all four
benchmarks. Val first, `chain` and `cos` from M2 as references; primary ACC K-hat. If it beats M2 `chain` by more than 2 x the larger seed std
on at least one benchmark and is not below it by that on any, it is scored once on test against frozen, diffusion, `a2f` and M2 `chain`.

**Step A result (12 Dec 2026; job 505271, tests 505270; git `df451b2`-dirty): stop by the rule, narrowly.** `reports/{exemplar_walk_maskcon_new_val,
cifar100/exemplar_walk_val, breeds_living17/exemplar_walk_val, breeds_entity30/exemplar_walk_val}/`. Val mAP, DINOv3-L, macro; conflicting images excluded.

| mAP | Cars | CIFAR-100 | Living-17 | Entity-30 |
|---|---|---|---|---|
| cosine | 0.800 | 0.765 | 0.793 | 0.813 |
| chain8 (M0, M2) | **0.858** | 0.851 | 0.809 | 0.824 |
| chain16 | 0.856 | 0.876 | 0.829 | 0.856 |
| chain32 | 0.851 | **0.886** | 0.845 | 0.877 |
| chain64 | 0.829 | 0.869 | **0.852** | **0.887** |
| chain128 | 0.777 | 0.823 | 0.848 | 0.877 |
| `chainauto` (mean t_c) | 0.852 (21.5) | 0.869 (17.4) | 0.839 (32.9) | 0.866 (43.7) |

- Chain1-8 on Cars and CIFAR-100 reproduce M0 exactly.
- **The best walk length grows with subclass size:** 8 on Cars (about 40 train images per subclass), 32 on CIFAR-100 (450), 64 on BREEDS (1,200).
  This supports the explanation of the BREEDS result. With the right length, chaining helps on BREEDS too (+0.059 / +0.074 over cosine; chain8 only +0.016 / +0.011).
- **`chainauto` fails the rule:** 0.006 below chain8 on Cars, and 0.017 / 0.013 / 0.021 below the best fixed t elsewhere. It does follow the trend
  (mean t_c 17-22 on Cars / CIFAR-100, 33-44 on BREEDS) and beats chain8 by +0.018 / +0.030 / +0.042 on the other three, but it picks lengths that are too short on BREEDS and CIFAR-100, and too long on Cars.
- **No single fixed t passes either, by a hair:** chain32 is within 0.01 of the best on Cars (-0.007), CIFAR-100 (0) and Living-17 (-0.007), but
  0.01001 below on Entity-30; chain16 is 0.01002 below on CIFAR-100. By the rule as written: stop, no step B without a new decision.
- p@5 stays a little below cosine for `chainauto` (Cars 0.877 vs 0.902, Living-17 0.888 vs 0.910), as for chain8 in M0.

**Decision after step A (12 Dec 2026, by the user):** step B runs with the walk length chosen per benchmark on val mAP: t = 8 (Cars), 32 (CIFAR-100),
64 (Living-17, Entity-30). This is a hyperparameter tuned on val with fine labels (as other ksub settings), not label-free; reported as such.
Cars t = 8 is M2's `chain` (train_similarity with 9 steps), so Cars is not retrained. Method `walk` in `configs/exemplar_{cifar100,breeds_*}.yaml`;
step B's rule (above) unchanged. Grid of powers of 2 only, not refined.
```
CONFIG=configs/exemplar_cifar100.yaml METHODS=walk sbatch slurm/train_exemplar.sh             # BREEDS: --mem=96G
CONFIG=configs/eval_repr_exemplar_walk_cifar100_val.yaml sbatch slurm/eval_representation.sh
```

**Step B result (13 Dec 2026; jobs 505314/505316/505318 training, 505315/505317/505319 R1-R5, tests 505320; git `a029b3e`-dirty): stop, `walk`
is not scored on test.** Val, mean ± std of 3 seeds; `chain` and `cos` from M2 / BREEDS above (same report directories). Conflicting images excluded.

| val | CIFAR-100 (t 32) | Living-17 (t 64) | Entity-30 (t 64) |
|---|---|---|---|
| ACC K-hat: `chain` (t 8) | **0.797 ± 0.008** | 0.755 ± 0.003 | 0.802 ± 0.004 |
| ACC K-hat: `walk` | 0.759 ± 0.008 | 0.726 ± 0.009 | 0.812 ± 0.011 |
| ACC K-hat: `cos` | 0.756 ± 0.008 | **0.801 ± 0.002** | **0.854 ± 0.007** |
| K-hat `chain` / `walk` / `cos` (true K_c) | 5.0 / 4.5 / 7.0 (5) | 6.3 / 3.4 / 5.4 (4) | 11.1 / 8.0 / 9.3 (8) |
| ACC oracle K `chain` / `walk` / `cos` | 0.902 / 0.867 / 0.908 | 0.886 / 0.827 / 0.903 | 0.909 / 0.898 / 0.910 |
| R4 var ratio `chain` / `walk` / `cos` | 0.773 / 0.841 / 0.745 | 0.753 / 0.839 / 0.728 | 0.678 / 0.768 / 0.653 |

- **Rule:** `walk` is below `chain` on CIFAR-100 (-0.038) and Living-17 (-0.029), and +0.010 on Entity-30, inside 2 x std (0.022). Stop.
- **A better retrieval similarity is not a better training target.** The longer walk fixes the over-estimated K (K-hat now 4.5 / 3.4 / 8.0 vs 5 / 4 / 8),
  but subclasses get looser (R4 var ratio +0.07 to +0.09) and ACC at oracle K drops. A long walk spreads each image's weight over many images; the
  loss then pulls a subclass together only weakly. On BREEDS the plain cosine target (`cos`) stays the best exemplar variant.
- **What stands:** the walk length matters for the training-free similarity (step A: mAP up to +0.074 on BREEDS), so M3 should use the
  per-benchmark t. For training, the exemplar family ends here: `chain` on Cars and CIFAR-100, below `a2f` except on Cars.

## Chaining inside ksub (spec, 13 Dec 2026, before any run)
Unknown-K ksub fails mostly where K-hat is wrong (under-estimating merges subclasses; docs/EXPERIMENT_KSUB.md). Instead of a silhouette or stability
K-hat, let the chained walk decide which over-split pieces belong together. Step 0 checks this without training; step 1 (only if step 0 passes)
puts it into ksub, either as its K estimator or as an over-split-then-merge readout (spec then). Conflicting images excluded everywhere.

**Chained K-hat** (`chain_k`, `lsgen/methods/exemplar.py`; criterion `chain` of `estimate_k`). Per coarse class, on the full L2-normalised frozen train
features: k-means into min(150, n / 5) pieces (more than the largest K_c, 50); t-step walks on the 15-NN graph from each piece; M_ab = share of
a walk started uniformly in piece a that ends in piece b. The pair with the highest density ratio (M_ab / n_b + M_ba / n_a) / (M_aa / n_a + M_bb / n_b),
which is 1 when walks have mixed the two completely, is merged while the ratio is >= 0.5; K-hat = the number of groups left. The 0.5 and the 150 are
fixed now, not tuned. t = the walk length chosen on val mAP (step A): 8 Cars, 32 CIFAR-100, 64 BREEDS; t / 2 and 2t are reported only.

**Step 0** (`configs/kest_chain_<benchmark>.yaml`, `scripts/compare_k_estimators.py`; val, seeds 0-2). Per benchmark against the estimator ksub
uses there now (Cars silhouette PCA-50, CIFAR-100 stability, Living-17 silhouette on full f, Entity-30 stability): K err (mean |K-hat - K_c|), share
under-estimated, and val ACC own (ksub's frozen readout: k-means with K-hat on train f, val to the nearest centroid). Rule, fixed now: `chain` passes on a
benchmark if its K err is lower by more than the larger seed std and its ACC own is not lower by more than 2 x the larger seed std. Step 1 if it passes
on at least two benchmarks and its ACC own is not lower by more than that on any. Otherwise stop.

**Step 0 result (13 Dec 2026; jobs 505877/505878, BREEDS rerun 505946/505947 after a node failure of 505879/505880; tests 505876; git `9e56826`-dirty):
passes on Cars only, so stop.** `reports/{kest_chain_val, cifar100/kest_chain_val, breeds_living17/kest_chain_val, breeds_entity30/kest_chain_val}/`.
Val, mean ± std of 3 seeds; conflicting images excluded.

| | K err current / `chain` | under current / `chain` | ACC own current / `chain` | `chain` at t/2, 2t: K err (ACC own) |
|---|---|---|---|---|
| Cars (t 8) | 5.50 / **2.33** | 0.50 / **0.08** | 0.748 / **0.812** | 7.88 (0.773), 2.04 (0.803) |
| CIFAR-100 (t 32) | **0.85** / 2.03 | 0.38 / 0.20 | **0.792** / 0.752 | 4.73 (0.651), 1.58 (0.703) |
| Living-17 (t 64) | **1.00** / 2.39 | 0.18 / 0.02 | **0.799** / 0.750 | 7.49 (0.515), 0.92 (0.778) |
| Entity-30 (t 64) | **0.93** / 5.98 | 0.20 / 0.00 | **0.850** / 0.714 | 16.0 (0.498), 2.32 (0.771) |

- **Cars passes clearly:** K err halves and ACC own +0.064, above every unknown-K ksub readout on Cars val so far (`a2f` 0.69-0.72). Here silhouette
  under-estimates half the classes, and chaining almost never does.
- **The other three fail:** stability / silhouette on full f are already within about 1 of K_c there, and `chain` over-estimates (+1.3 to +6.0).
- **The walk length that is best for retrieval is too short for K-hat:** doubling t lowers K err on every benchmark (Living-17 0.92, below the
  current 1.00, but ACC own 0.778 vs 0.799) and starts under-estimating (under 0.41-0.63). There is no single walk length that does both.
- So chaining helps where subclasses are small and many (Cars: up to 50 per class, about 40 train images each), which is the case silhouette handles
  worst. As a general K estimator it does not beat stability. Not tried, and it would be a new spec: `chain` on Cars only, or the walk length set
  per class from step A's plateau.

**Step 1, Cars only (spec, 13 Dec 2026, decided by the user after step 0).** ksub's K estimator is already chosen per benchmark on val by lowest
K err (docs/EXPERIMENT_KSUB.md "K estimators", docs/EXPERIMENT_BREEDS.md); with `chain` among the candidates that rule picks it on Cars only
(2.33 vs 5.50) and keeps stability / silhouette elsewhere, so only Cars is rerun. `configs/ksub_maskcon_new_chain.yaml`: the frozen and `a2f` arms of
configs/ksub_maskcon_new_merge.yaml with only the K estimator changed (chain_k, t = 8, training and readout). Seeds 0-2, val.
- Primary: val ACC own (the model's own assignment, the number the estimator changes); secondary R2 ACC K-hat, ACC oracle K, ARI boot, K err.
- References on val: `a2f` with silhouette 0.743 ± 0.040 (ACC own), frozen with silhouette 0.749 ± 0.033, frozen with `chain` 0.812 ± 0.014 (step 0).
- Rule, fixed now: `a2f` with `chain` goes to test if its ACC own beats `a2f` with silhouette by more than 2 x the larger seed std. On test, scored
  once with frozen + `chain`, against frozen and `a2f` (silhouette) of configs/ksub_maskcon_new_a2f_test.yaml; primary R2 ACC K-hat and ACC own.

**Step 1 result (13 Dec 2026; job 506438 training, 506439 val R1-R5, 506762 test R1-R5; git `686ad11`-dirty): passes on val, holds on test.**
`reports/ksub_maskcon_new_chain_{val,test}/` (summary.md from scripts/summarize_ksub.py); silhouette rows from `reports/ksub_maskcon_new_{merge_val,a2f_test}/`.
Cars `maskcon_new`, DINOv3-L, mean ± std of 3 seeds; conflicting images excluded (211).

| | val ACC own | val ACC oracle K | test ACC own | test ACC K-hat (R2) | test ACC oracle K | test ARI boot | K err |
|---|---|---|---|---|---|---|---|
| frozen, silhouette K-hat | 0.749 ± 0.033 | 0.810 | 0.719 ± 0.034 | 0.660 | 0.800 | 0.874 | 5.42 |
| `a2f`, silhouette K-hat | 0.743 ± 0.040 | 0.817 | 0.713 ± 0.042 | 0.679 ± 0.046 | 0.810 ± 0.026 | 0.890 | 5.42 |
| frozen, chained K-hat | 0.811 ± 0.008 | 0.810 | 0.788 ± 0.009 | 0.660 | 0.800 | 0.874 | 1.42 |
| **`a2f`, chained K-hat** | **0.836 ± 0.011** | **0.845** | **0.813 ± 0.007** | **0.701 ± 0.010** | **0.830 ± 0.007** | **0.916** | 2.33 |

- **Rule:** val ACC own +0.093 over `a2f` with silhouette (bar 2 x 0.040 = 0.080): to test. **Test: +0.100** (0.813 vs 0.713), with a seed std six times smaller.
- The chained K-hat helps twice: frozen with it gains +0.069 on test without training, and training with 2 x the chained K-hat adds +0.025 on top.
  ACC oracle K also rises (0.830 vs 0.810): training with about the right number of prototypes gives a better z.
- R2 ACC K-hat re-estimates K on z with R2's own silhouette, so it does not see the estimator; it still rises (0.701 vs 0.679) but within std.
  Against M2 `exemplar` on test (0.727 ± 0.007) it is lower: R2's silhouette K-hat is the weak part there, which ACC own avoids.
- The frozen-chain row re-estimates K at readout with 60 pieces instead of 150 (`readout_k_max`), hence K err 1.42 vs 2.33; ACC own as step 0.
- Cars only: on the other three benchmarks the val rule keeps stability / silhouette (step 0), so their ksub runs are unchanged.

**Correction (13 Dec 2026, after step 1).** Step 0 compared `chain` with `sil_pca50` only. The split-test experiment of 8 Dec
(docs/EXPERIMENT_KSUB.md, "Split-test K estimators") had already chosen `split_ad` on Cars by the same lowest-K-err rule, on val: K err 1.67 and
ACC own 0.806 ± 0.008, against `chain` 2.33 and 0.812 ± 0.014 (`reports/kest_split_maskcon_new_val/`). It was never used in a ksub run. So the
step 1 statement "the rule picks `chain` on Cars" is wrong: with all candidates, the rule picks `split_ad`, and ACC own is tied within one std.
The step 1 test result stands as measured (a2f with `chain` 0.813 ± 0.007), but it does not show that chaining is the best K estimator on Cars;
a2f with `split_ad` was never run.

## Chained K-hat on Cars make (spec, 13 Dec 2026, before any run)
Does the Cars result carry over to the other Cars label scheme (coarse = 49 makes, subclass = 189 make-models, K_c 1-22, ~40 train images per
subclass)? Conflicting images excluded (make list: 154).

**Step 0 (val, frozen DINOv3-L, seeds 0-2; `configs/kest_chain_make.yaml`).** Candidates: `sil_pca50` (ksub's estimator in `ksub_make_a2f`),
`split_ad` (the 8 Dec val choice on this scheme: K err 0.91, ACC own 0.759), `chain` with t = 8 (carried over from maskcon_new: same images, same
subclass size; not tuned here); `chain` at t = 4 and 16 report only. **Rule, fixed now** (rule 1 of the split test): lowest mean K err; within one seed
std of the next -> lower share under-estimated; then higher val ACC own.
**Step 1, only if `chain` is chosen:** the `a2f` and `frozen` arms of `configs/ksub_make_a2f.yaml` with only the K estimator changed, scored once on
test against `reports/ksub_make_a2f/` (`sil_pca50`: ACC own frozen 0.705, a2f 0.705 ± 0.016); primary ACC own, a difference counts above 2 x the
larger seed std. If `split_ad` is chosen: stop and report; a2f with `split_ad` (on both Cars schemes) would be the next spec.
```
CONFIG=configs/kest_chain_make.yaml sbatch -p cpu --gres=none slurm/compare_k_estimators.sh
```

## M1: DeepDPM baseline (spec, 13 Dec 2026, before any code or run)
A published method that infers K while clustering (Ronen, Finder & Freifeld, CVPR 2022; official code https://github.com/BGU-CS-VIL/DeepDPM, commit
`95c9376`, cloned to `external/DeepDPM`, not committed). Its `DeepDPM.py` clusters precomputed embeddings with a Dirichlet-process GMM fitted by
a clustering net plus split / merge moves. Here it replaces "k-means with a K estimator" inside each coarse class, on frozen DINOv3-L. All five
benchmarks (Cars maskcon_new and make, CIFAR-100, Living-17, Entity-30); conflicting images excluded (`load_split`).
- **Input, per coarse class:** L2-normalised frozen train features, PCA fitted on that class's train images, to d dimensions (a 1024-d Gaussian per
  cluster is not estimable from ~40-1,200 images per subclass). DeepDPM sees no labels (`--use_labels_for_eval` off). Val / test images are only
  assigned (argmax of the trained clustering net), never fitted.
- **Settings:** the repo's defaults for embeddings (init_k 1, 500 epochs, isotropic NIW prior, its default input normalisation), seeds 0-2. The one
  choice, fixed now: d in {16, 32, 50}, chosen per benchmark on val ACC own (as other baselines' settings are chosen on val), then scored once on test.
- **Metrics:** ACC own (Hungarian ACC of its own assignment, classes with K_c >= 2) and K err, as ksub's summaries; references on the same split:
  frozen k-means with the val-chosen K-hat, and `a2f`. No R1-R5: DeepDPM does not change the embedding.
- **Question:** does a method that learns K beat a K estimator + k-means? Reported whatever it shows; nothing downstream depends on it.
- **Environment (changed 15 Dec, before any run, on the user's request):** the `diffusion` env (Python 3.10, torch 2.9), not a separate one. The
  repo's pinned pytorch-lightning 1.2.10, torchmetrics 0.2.0 and kmeans-pytorch 0.3 sit in `external/deepdpm_libs` (6 MB, not committed) and are seen
  only by `scripts/run_deepdpm.py`. Version check before the runs: same inputs (3 Cars classes, d = 32, seeds 0-2) in `diffusion` and in the
  repo's pinned versions; compared label-free (K, ARI of the two assignments against the ARI between seeds).
  **Passed** (jobs 512630, 512661): K 4/4/5 vs 4/4/4, 14/14/10 vs 13/13/11, 2/2/2 vs 2/2/2 (`diffusion` vs pinned); ARI across versions
  0.58 / 0.55 / 0.61, between seeds within a version 0.60 / 0.59 / 0.59 and 0.70 / 0.55 / 0.63. Not bit-identical, but no further apart than two seeds.
- **Around the unmodified code** (`scripts/run_deepdpm.py`): val / test are never given to DeepDPM (its test loader is for logging only); loader
  worker processes off; the trained net is kept to assign val / test; the seed is set outside too, because `DeepDPM.py` ignores `--seed 0`.
- **Order:** Cars maskcon_new and CIFAR-100 first (`configs/deepdpm_{maskcon_new,cifar100}.yaml`, `slurm/run_deepdpm.sh`, CPU); the other three after
  (jobs 512672, 512673).

### Step 0 result on Cars make (val, frozen DINOv3-L, seeds 0-2; job 508901, `reports/kest_chain_make_val/summary.md`)
Conflicting images excluded (59 / 8 / 87).

| estimator | K err | under | bias | ACC own (val) |
|---|---|---|---|---|
| sil_pca50 (ksub's current) | 2.078 ± 0.195 | 0.378 | +0.17 | 0.727 ± 0.003 |
| split_ad (8 Dec choice) | 0.911 ± 0.038 | 0.222 | -0.11 | 0.759 ± 0.003 |
| **chain, t = 8** | **0.844 ± 0.051** | 0.267 | +0.09 | **0.794 ± 0.004** |
| chain t = 4 (report only) | 1.633 ± 0.067 | 0.000 | +1.63 | 0.759 ± 0.004 |
| chain t = 16 (report only) | 0.878 ± 0.019 | 0.333 | -0.74 | 0.760 ± 0.005 |

**The rule picks `chain`:** lowest K err, 0.067 below `split_ad`, more than one seed std (0.051), so the tie-breaks are not reached; it also has the
highest ACC own (+0.035 over `split_ad`, +0.067 over `sil_pca50`). t = 8 carried over from maskcon_new without tuning; t = 4 over-splits,
t = 16 under-splits (K err close, ACC own -0.034). Step 1 runs: `configs/ksub_make_chain.yaml`, test once against `reports/ksub_make_a2f/`.

### Step 1 result on Cars make (test, DINOv3-L, seeds 0-2; jobs 509904 train, 509905 R1-R5, 509906 summary; `reports/ksub_make_chain/summary.md`)
Conflicting images excluded (59 / 8 / 87). Against `reports/ksub_make_a2f/` (same arms, `sil_pca50` K-hat):

| arm | K estimator | ACC own | K err | ACC oracle K | ACC K-hat (R2) |
|---|---|---|---|---|---|
| frozen | sil_pca50 | 0.705 ± 0.004 | 2.034 ± 0.116 | 0.782 | 0.698 |
| a2f | sil_pca50 | 0.705 ± 0.016 | 2.034 ± 0.116 | 0.802 ± 0.004 | 0.715 ± 0.006 |
| frozen | **chain t = 8** | **0.764 ± 0.005** | **0.537 ± 0.012** | 0.782 | 0.698 |
| a2f | **chain t = 8** | **0.767 ± 0.015** | 0.537 ± 0.031 | 0.810 ± 0.006 | 0.727 ± 0.005 |

**The chained K-hat holds on test:** ACC own +0.059 (frozen) and +0.062 (a2f) over `sil_pca50`, above 2 x the larger seed std (0.010 / 0.032);
K err falls from 2.03 to 0.54. As on maskcon_new, training does not add to ACC own beyond the better K (a2f vs frozen +0.003, a tie); it does
raise R2's own clustering (ACC oracle K +0.028, ACC K-hat +0.029 over frozen). `chain` is now ksub's K estimator on both Cars schemes.

### M1 result: DeepDPM on Cars maskcon_new and CIFAR-100 (15 Dec 2026; frozen DINOv3-L, seeds 0-2; jobs 512672, 512673)
`reports/deepdpm/summary.md`, `reports/cifar100/deepdpm/summary.md`. Conflicting images excluded (98 / 12 / 101 and 68 / 5 / 17).

| val ACC own (K err) | d = 16 | d = 32 | d = 50 |
|---|---|---|---|
| Cars maskcon_new | **0.492 ± 0.017** (11.92) | 0.303 ± 0.012 (17.58) | 0.223 ± 0.012 (20.04) |
| CIFAR-100 | 0.716 ± 0.005 (2.65) | **0.791 ± 0.004** (1.02) | 0.734 ± 0.005 (1.12) |

| test, d chosen on val | Cars ACC own | Cars K err | CIFAR-100 ACC own | CIFAR-100 K err |
|---|---|---|---|---|
| DeepDPM | 0.476 ± 0.018 | 11.92 ± 0.19 | 0.793 ± 0.004 | 1.02 ± 0.08 |
| frozen, val-chosen K-hat + k-means | 0.788 ± 0.009 | 1.42 ± 0.26 | 0.791 ± 0.015 | 0.85 ± 0.05 |
| ksub a2f | 0.813 ± 0.007 | 2.33 ± 0.07 | 0.788 ± 0.017 | 0.85 ± 0.05 |

- **CIFAR-100 (5 subclasses, ~450 train images each): a tie** with K estimator + k-means and with `a2f` (differences <= 0.005).
- **Cars (6-50 subclasses, ~37 train images each): it fails,** -0.31 below K estimator + k-means. K is too small in every class (12.6 on average,
  true 24.5).
- Answer to the M1 question: learning K does not beat a K estimator + k-means on either dataset.
- Limits: on Cars the chosen d is the edge of the fixed grid, so d < 16 might do better (not run); settings are the repo's defaults, whose example
  embeddings are UMAP, not PCA. The claim is about DeepDPM with its default settings.
- Not run: Cars make, Living-17, Entity-30.
