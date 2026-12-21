# BREEDS: third benchmark (plan, decided 8 Dec 2026)

Why: the ksub failure analysis (docs/EXPERIMENT_KSUB.md, "Failure analysis") shows that most failures are shared with frozen DINOv3-L. They are
near-twin subclasses that the global embedding cannot separate (Cars model years, trims and rebadges), plus under-estimated K-hat. Cars and CIFAR-100
(32 px) alone cannot separate "method limit" from "labels you cannot see". BREEDS (Santurkar et al., ICLR 2021) is the standard benchmark for hidden
subpopulations under a coarse label, with visually distinct subclasses at full resolution. Everything we ran with DINOv3 and ksub is re-run here,
with the settings fixed in advance as below. Nothing is chosen on test. Conflicting images are excluded from every split (`load_split`), and
every report states the count.

## Data (milestone 0; docs/DATA_BREEDS.md)
- Subsets: **Living-17** (17 superclasses x 4 ImageNet classes, K_c = 4) and **Entity-30** (30 x 8, K_c = 8). The class lists are the official
  benchmarks' (source and target subclasses together), from the official hierarchy files. Coarse = superclass, hidden subclass = ImageNet class.
- Images: ImageNet ILSVRC-2012 from the Hugging Face mirror (image-net.org was unreachable), centre-cropped to 224 px.
- Done (8 Dec 2026): Living-17 91,800 images, 1,215 excluded; Entity-30 319,828 images, 1,312 excluded (docs/DATA_BREEDS.md "Counts").
- Splits: train / val (10% of ImageNet train) / test = ImageNet val (50 per class).
- Conflicting images: SSCD check at 0.75, the Stanford Cars / CIFAR-100 value.
- Caveat for the paper: DINOv3's LVD-1689M was curated partly by retrieval around ImageNet, so frozen DINOv3 may have an advantage here.

## Representations (milestone 1, frozen; milestone 4, baselines)
- Frozen: DINOv3-B, DINOv3-L, CLIP-L, SSCD (CLS / global features); R1-R5 on test with k-means, and diffusion maps for DINOv3-B / L
  (docs/EXPERIMENT_CLUSTERING.md settings, unchanged). Configs per subset: `configs/features_breeds_<subset>.yaml` (embeddings of
  train / val / test), `configs/eval_repr_breeds_<subset>.yaml` (k-means, all tables -> `reports/breeds_<subset>/repr/`) and
  `configs/eval_repr_breeds_<subset>_diffusion.yaml` (R2 / R5 -> `reports/breeds_<subset>/repr_diffusion/`).

### Milestone 1 results (test, seed 0, 224 px; jobs 497133-497139, 8 Dec 2026)
Conflicting images are excluded: Living-17 1,032 train / 77 test, Entity-30 1,064 train / 123 test. Values are macro over superclasses.
The "+ diffusion" rows take R1 / R3 / R4 from the frozen encoder. oK = oracle K (uses K); K^ = label-free K-hat (true K_c is 4 on
Living-17, 8 on Entity-30). The 95% CIs are bootstrap over images within superclass; K^ CIs are subsampled (0.632) and need not contain
the full-data estimate.

**Living-17** (17 x 4)

| Method | kNN coarse | probe coarse | Recall@1 | fine probe | ACC oK | NMI oK | ARI oK | ACC K^ | NMI K^ | ARI K^ | K^ | d0/d1 | d1/d2 | var_ratio | ARI seeds | ARI boot |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| frozen DINOv3-B (k-means) | 0.988 | 0.987 | 0.867 | 0.909 | 0.818 | 0.681 | 0.659 | 0.730 | 0.636 | 0.582 | 4.4 | 0.758 | 0.834 | 0.805 | 0.929 | 0.841 |
| frozen DINOv3-B + diffusion | 0.988 | 0.987 | 0.867 | 0.909 | 0.807 | 0.676 | 0.645 | 0.796 | 0.684 | 0.645 | 4.2 | 0.758 | 0.834 | 0.805 | 0.999 | 0.864 |
| frozen DINOv3-L (k-means) | 0.992 | 0.991 | 0.896 | 0.925 | 0.877 | 0.754 | 0.741 | 0.775 | 0.718 | 0.672 | 5.1 | 0.674 | 0.855 | 0.732 | 0.977 | 0.920 |
| frozen DINOv3-L + diffusion | 0.992 | 0.991 | 0.896 | 0.925 | 0.876 | 0.752 | 0.738 | 0.804 | 0.743 | 0.695 | 4.3 | 0.674 | 0.855 | 0.732 | 0.998 | 0.924 |
| frozen CLIP-L | 0.979 | 0.980 | 0.830 | 0.908 | 0.795 | 0.649 | 0.615 | 0.593 | 0.535 | 0.433 | 3.1 | 0.790 | 0.679 | 0.833 | 0.904 | 0.784 |
| frozen SSCD | 0.791 | 0.718 | 0.674 | 0.774 | 0.559 | 0.304 | 0.263 | 0.286 | 0.033 | 0.030 | 1.2 | 0.967 | 0.980 | 0.975 | 0.413 | 0.279 |

**Entity-30** (30 x 8)

| Method | kNN coarse | probe coarse | Recall@1 | fine probe | ACC oK | NMI oK | ARI oK | ACC K^ | NMI K^ | ARI K^ | K^ | d0/d1 | d1/d2 | var_ratio | ARI seeds | ARI boot |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| frozen DINOv3-B (k-means) | 0.955 | 0.953 | 0.899 | 0.944 | 0.828 | 0.794 | 0.717 | 0.771 | 0.783 | 0.685 | 8.9 | 0.716 | 0.938 | 0.741 | 0.896 | 0.830 |
| frozen DINOv3-B + diffusion | 0.955 | 0.953 | 0.899 | 0.944 | 0.829 | 0.800 | 0.715 | 0.789 | 0.795 | 0.693 | 8.8 | 0.716 | 0.938 | 0.741 | 0.999 | 0.863 |
| frozen DINOv3-L (k-means) | 0.964 | 0.965 | 0.924 | 0.956 | 0.883 | 0.854 | 0.793 | 0.812 | 0.830 | 0.750 | 10.2 | 0.647 | 0.950 | 0.676 | 0.967 | 0.907 |
| frozen DINOv3-L + diffusion | 0.964 | 0.965 | 0.924 | 0.956 | 0.862 | 0.851 | 0.773 | 0.783 | 0.826 | 0.717 | 10.4 | 0.647 | 0.950 | 0.676 | 0.996 | 0.903 |
| frozen CLIP-L | 0.951 | 0.954 | 0.865 | 0.934 | 0.791 | 0.752 | 0.671 | 0.654 | 0.682 | 0.555 | 7.5 | 0.735 | 0.801 | 0.759 | 0.878 | 0.799 |
| frozen SSCD | 0.693 | 0.532 | 0.555 | 0.717 | 0.438 | 0.306 | 0.199 | 0.151 | 0.040 | 0.019 | 1.3 | 0.969 | 0.988 | 0.973 | 0.329 | 0.221 |

- **Same order as on Cars and CIFAR-100:** DINOv3-L > DINOv3-B > CLIP-L >> SSCD on every partition metric. Frozen DINOv3-L is the
  reference for milestones 2-3.
- **At known K the hidden subclasses are largely recoverable:** DINOv3-L ACC oK is 0.877 on Living-17 and 0.883 on Entity-30 (CIFAR-100 0.892,
  Cars maskcon_new 0.800). Chance differs with K_c, so compare within a subset, not across.
- **Unknown K costs 0.07-0.10 ACC** (L: 0.877 -> 0.775, 0.883 -> 0.812). K-hat overshoots on both subsets: 5.1 for K = 4 and 10.2 for
  K = 8. This is the opposite of Cars, where K-hat falls short.
- **Diffusion maps do not help consistently.** The EXPERIMENT_CLUSTERING rule is "> +0.03 ACC K^ over k-means". On Living-17, B passes
  (+0.066) and L just misses (+0.029). On Entity-30, B gives +0.018 and L is worse (-0.029 K^, -0.021 oK). Diffusion is again far more stable
  across seeds (ARI seeds >= 0.996). The milestone 2-3 references stay k-means, as planned.
- Caveat (see Data): DINOv3's pre-training data was curated partly by retrieval around ImageNet.

- Baselines, after ksub (milestone 4), CIFAR-100 protocol unchanged: SupCon, SimCLR, SupCon + SimCLR, MaskCon, FALCON, GEORGE, SCGM-G, LeJEPA on
  DINOv3-B (seed 0), and SCGM-G-L on DINOv3-L (seeds 0-2).

### Milestone 4 spec (13 Dec 2026, before any baseline run)
- Configs per subset, copies of the CIFAR-100 ones with only data_config / labels / crop (`center_224`) and the K-using settings changed:
  `configs/repr_baselines_breeds_<subset>.yaml` (FALCON and SCGM-G `num_fine` = 68 / 240, the total number of ImageNet classes),
  `configs/repr_george_breeds_<subset>.yaml` (`max_k` = K_c + 2: 6 / 10), `configs/repr_scgm_large_breeds_<subset>.yaml`,
  `configs/eval_repr_breeds_<subset>_baselines.yaml` (R1-R5 on test -> `reports/breeds_<subset>/repr/`). Recipe unchanged: last 4 blocks + head,
  50 epochs, batch 256, last epoch used (no model selection); uses K: FALCON, SCGM-G (and GEORGE's search range).
- Nothing is chosen: every baseline is scored once on test. Primary R2 ACC K-hat against frozen DINOv3-B (the same backbone; Living-17 0.730,
  Entity-30 0.771) and, for SCGM-G-L, against frozen DINOv3-L and ksub a2f (milestone 3). A difference counts above 2 x the larger seed std
  (seed-0 baselines: outside the bootstrap CI of the frozen row).
- Cost (CIFAR-100: about 1 h per method on 45k images): Living-17 (78.5k train) about 2 h per method; Entity-30 (276k) about 6 h per method,
  one method per job with 24 h. SCGM-G-L on Entity-30 (3 seeds of DINOv3-L in one job) is submitted after the Living-17 run gives its time.

## ksub, known K (milestone 2; DINOv3-L, seeds 0-2)
- Batch: every superclass in every batch, m = 3 K_c images per class (about 3 per subclass, as CIFAR-100's 16 / 5): Living-17 17 x 12 = 204,
  Entity-30 30 x 24 = 720. Other settings as `configs/ksub_cifar100.yaml`.
- Two candidates, the best known-K configurations so far, both with lambda_coarse 0.1, lambda_sub = lambda_var = 1:
  `cars_final` (tau_a 0.025, k-means refresh every epoch; `configs/ksub_maskcon_new_final.yaml`) and `cifar_best` (tau_a 0.05, EMA prototypes;
  `sub_var_coarse01` of `configs/ksub_cifar100.yaml`).
- **Choice on val, fixed before any result, per subset:** highest mean val ACC own; within one seed std -> `cifar_best` (simpler: no refresh).
  Only the winner and frozen DINOv3-L are scored on test.
- Configs: `configs/ksub_breeds_<subset>.yaml` (arms `frozen`, `cars_final`, `cifar_best`; run names `ksub_<arm>_large_s<seed>`),
  `configs/eval_repr_ksub_breeds_<subset>_val.yaml` (R1-R5 on val -> `reports/breeds_<subset>/ksub_val/`); `scripts/summarize_ksub.py` gives
  ACC own on val. The test config for the winner is written after the choice.

### Living-17 sweep (val only, DINOv3-L, seeds 0-2; spec 11 Dec 2026, before any sweep result)
The two candidates above were tuned on CIFAR-100 and Cars. `configs/ksub_breeds_living17_tune.yaml` varies one thing at a time around `cifar_best`:
tau_a 0.025, k-means refresh every 10 epochs, both; lambda_coarse 0.03 / 0.3; lambda_sub 2; var_floor 0.5.
- **Choice rule, fixed before any result:** highest mean val ACC own; if `cifar_best` is within one seed std of it -> keep `cifar_best`.
- The sweep was prompted by the Living-17 test result of `cifar_best` (ACC oracle K 0.863 vs frozen 0.877), so Living-17 test is no longer
  unseen: only the winner is scored on it, reported next to `cifar_best`. Entity-30, not yet scored with ksub, is the clean check.
- `cars_final` is also scored on Living-17 test (added 11 Dec 2026, after the `cifar_best` test result): report only, the val choice stands.
- **Result (val, 11 Dec 2026; `reports/breeds_living17/ksub_tune_val/`):** `ta0025` wins by the rule, ACC own 0.882 ± 0.000 vs `cifar_best` 0.875 ± 0.004
  (frozen 0.870). It goes to test (`configs/eval_repr_ksub_breeds_living17_tune_test.yaml`). Conflicting images excluded (Living-17 1,215).

### Milestone 2 results (test, DINOv3-L, seeds 0-2; 11 Dec 2026)
`reports/breeds_<subset>/ksub_test/summary.md` (R1-R5 jobs 500514, 501074, 501989). Mean ± seed std; frozen has no seed std. Conflicting images are
excluded (test: Living-17 77, Entity-30 123). Val choices: Living-17 `cifar_best` by the original rule, then `ta0025` from the sweep; Entity-30 `cifar_best`
(val ACC own 0.913 ± 0.002 vs `cars_final` 0.910 ± 0.002, frozen 0.906).

| subset | run | ACC oracle K | ACC own | NMI oracle K | ARI boot | fine probe | probe coarse | d1/d2 |
|---|---|---|---|---|---|---|---|---|
| Living-17 | frozen | **0.877** | 0.862 ± 0.001 | **0.754** | 0.920 | **0.925** | 0.991 | **0.855** |
| | `cifar_best` | 0.863 ± 0.003 | 0.860 ± 0.001 | 0.753 | 0.976 | 0.910 | 0.992 | 0.915 |
| | `cars_final` (report only) | 0.868 ± 0.001 | **0.867 ± 0.001** | 0.745 | **0.994** | 0.913 | 0.990 | 0.927 |
| | `ta0025` (sweep winner) | 0.868 ± 0.002 | **0.867 ± 0.002** | 0.746 | **0.994** | 0.909 | 0.991 | 0.927 |
| Entity-30 | frozen | 0.883 | 0.902 ± 0.001 | 0.854 | 0.907 | **0.956** | **0.965** | **0.950** |
| | `cifar_best` | **0.908 ± 0.002** | **0.909 ± 0.002** | **0.877** | **0.991** | 0.941 | 0.789 | 1.006 |

- **Entity-30: ksub beats frozen**, as on val: +0.025 ACC oracle K (95% CIs do not overlap), +0.007 ACC own, ARI boot 0.907 -> 0.991. Cost: the
  linear coarse probe drops to 0.79 (kNN coarse is unchanged) and d1/d2 passes 1.
- **Living-17: level.** The sweep (tau_a 0.025) recovers fox (ACC own 0.72 -> 0.82) and gains +0.007 ACC own over `cifar_best`, +0.005 over frozen;
  frozen keeps +0.009 ACC oracle K, mostly butterfly (its test-time k-means reaches 0.945; with train centroids it is 0.647). Only stability is a clear gain.
- Unknown-K arms use these settings: Living-17 `ta0025`, Entity-30 `cifar_best`.

## ksub, unknown K (milestone 3; DINOv3-L, seeds 0-2)
1. K estimators on val (`scripts/compare_k_estimators.py`): sil_pca50_k25, sil_pca50, sil_full, sil_up, stability, eigengap (k_max 60). The choice
   rule is the one in docs/EXPERIMENT_KSUB.md "K estimators": lowest K err; within one seed std -> lower under share; then higher val ACC own.
   Run 11-12 Dec 2026 (`configs/kest_breeds_<subset>.yaml` -> `reports/breeds_<subset>/kest_val/`); the split tests are in `kest_split_val/`.
   Result (val, K err / under / ACC own): Living-17 sil_full 1.00 ± 0.20 / 0.18 / 0.799 and stability 1.00 ± 0.18 / 0.49 / 0.746 tie on
   K err, so the lower under share picks **sil_full**; sil_pca50 (= sil_pca50_k25) 1.96 / 0.14 / 0.778. Entity-30 **stability** 0.93 ± 0.25 /
   0.20 / 0.850, ahead of sil_pca50 1.56 / 0.17 / 0.855 and sil_full 2.77. sil_up and eigengap over-split on both (K err 4.8-24), as do the
   split tests (K err 22-52). The two subsets choose different estimators.
2. Test with the chosen estimator: frozen, a1 and a2f (k_over 2, `readout: frozen`). Analysis as in "a2f on test": primary R2 ACC K-hat; secondary
   R5 ARI boot and R4 var ratio; alongside ACC own, K err, ACC oracle K. A difference counts above 2 x the larger seed std.
   Configs `configs/ksub_breeds_<subset>_khat.yaml` (milestone 2 weights: Living-17 ta0025, Entity-30 cifar_best; EMA prototypes, no refresh)
   and `configs/eval_repr_ksub_breeds_<subset>_khat_test.yaml` -> `reports/breeds_<subset>/ksub_khat_test/`.
   Report only (decided after the estimator results, before any unknown-K result): Living-17 also with stability
   (`configs/ksub_breeds_living17_khat_stab.yaml` -> `ksub_khat_stab_test/`), so one estimator covers every benchmark; no choice is made from it.

### Milestone 3 results (test, DINOv3-L, seeds 0-2; 12-13 Dec 2026)
`reports/breeds_<subset>/ksub_khat_test/summary.md`, `reports/breeds_living17/ksub_khat_stab_test/summary.md` (training jobs 504119-504124,
504146-504148; R1-R5 504125, 504126, 504149; summaries 508534-508536). Mean ± seed std. Conflicting images are excluded (test: Living-17 77,
Entity-30 123). ACC K-hat (R2) = the evaluator's own silhouette K-hat on z; ACC own = the run's own readout with the run's estimator.

| subset (estimator) | run | ACC K-hat (R2) | K-hat (R2) | ACC own | K err (own) | ACC oracle K | ARI boot | probe coarse |
|---|---|---|---|---|---|---|---|---|
| Living-17 (sil_full) | frozen | 0.775 | 5.1 | 0.804 ± 0.011 | 1.00 | **0.877** | 0.920 | **0.991** |
| | a1 | 0.827 ± 0.005 | **4.1** | **0.833 ± 0.009** | **0.39** | 0.844 ± 0.013 | 0.948 | **0.991** |
| | a2f | **0.848 ± 0.010** | 4.5 | 0.809 ± 0.012 | 1.00 | **0.877 ± 0.007** | **0.986** | 0.989 |
| Living-17 (stability, report only) | frozen | 0.775 | 5.1 | 0.745 ± 0.036 | 1.00 | 0.877 | 0.920 | 0.991 |
| | a1 | 0.743 ± 0.034 | 3.6 | 0.641 ± 0.012 | 1.31 | 0.769 ± 0.034 | 0.833 | 0.991 |
| | a2f | 0.851 ± 0.007 | 4.4 | 0.740 ± 0.031 | 1.00 | 0.874 ± 0.009 | 0.981 | 0.990 |
| Entity-30 (stability) | frozen | 0.812 | 10.2 | **0.848 ± 0.017** | **0.93** | 0.883 | 0.907 | **0.965** |
| | a1 | 0.856 ± 0.017 | 7.7 | 0.659 ± 0.031 | 2.49 | 0.867 ± 0.015 | 0.943 | 0.774 |
| | a2f | **0.880 ± 0.012** | **8.1** | 0.844 ± 0.020 | **0.93** | **0.891 ± 0.010** | **0.968** | 0.861 |

- **Primary (R2 ACC K-hat): a2f beats frozen on both subsets**, +0.073 on Living-17 and +0.068 on Entity-30 (bar 2 x std = 0.020 / 0.024),
  and a1 by +0.021 / +0.024. Same picture as CIFAR-100 test (0.858 vs 0.778).
- **The gain is in how readable K is, not in the partition at a given K.** a2f's own readout keeps the frozen K-hat and is level with frozen
  (ACC own 0.809 vs 0.804, 0.844 vs 0.848). On a2f's z the evaluator's silhouette finds K close to K_c (4.5 vs 5.1, 8.1 vs 10.2), and that is
  where the +0.07 comes from. ACC oracle K is level with frozen (0.877, 0.891 vs 0.883).
- **a1 depends on the estimator; a2f does not.** With stability, a1 re-estimates K on its trained z and under-estimates (Entity-30 K err 2.49:
  in several superclasses 4 for K_c = 8), so ACC own drops to 0.66. a2f with stability on Living-17 matches a2f with sil_full on R2 (0.851 vs 0.848).
  On Living-17 with sil_full, a1 has the best own readout (0.833, K err 0.39).
- **Cost:** the linear coarse probe on Entity-30 falls (0.965 -> 0.861 a2f, 0.774 a1); kNN coarse is unchanged (0.966 / 0.970).
- **Chaining on BREEDS:** the chained K-hat fails its val gate on both subsets (docs/EXPERIMENT_EXEMPLAR.md, "Chaining inside ksub", step 0:
  K err 2.39 / 5.98 vs 1.00 / 0.93), so by the rule fixed there, ksub on BREEDS keeps sil_full / stability; no chained ksub run is owed.
  Exemplar ksub (`chain`) on test: 0.786 ± 0.022 / 0.832 ± 0.004 ACC K-hat, below a2f.

## Failure analysis (milestone 5)
`scripts/ksub_failures.py` with known and unknown K on both subsets; a BREEDS tab on the results artifact. Diagnostic only.
- One config per subset (`configs/ksub_failures_breeds_<subset>.yaml`): DINOv3-L k-means with K_c and with K-hat as references; ksub with known K
  (Living-17 `ta0025`, Entity-30 `cifar_best`), a2f and a1. Seeds 0-2, test, conflicting images excluded (Living-17 77, Entity-30 123).
- Report: `reports/breeds_failures.md`, figures and tables in `reports/breeds_<subset>/ksub_failures/` (jobs 513977, 513260). Also on the results artifact (ksub failures tab; charts only, no ImageNet photos):
```
CONFIG=configs/ksub_failures_breeds_living17.yaml sbatch slurm/ksub_failures.sh
CONFIG=configs/ksub_failures_breeds_entity30.yaml sbatch --mem=128G --time=06:00:00 slurm/ksub_failures.sh   # 276k train embeddings per run
```

## Out of scope for now
Generation (DiT at 256 px), Nonliving-26 / Entity-13, patch pooling (docs/EXPERIMENT_CSPEC.md).
