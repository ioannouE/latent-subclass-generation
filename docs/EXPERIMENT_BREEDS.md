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

## ksub, known K (milestone 2; DINOv3-L, seeds 0-2)
- Batch: every superclass in every batch, m = 3 K_c images per class (about 3 per subclass, as CIFAR-100's 16 / 5): Living-17 17 x 12 = 204,
  Entity-30 30 x 24 = 720. Other settings as `configs/ksub_cifar100.yaml`.
- Two candidates, the best known-K configurations so far, both with lambda_coarse 0.1, lambda_sub = lambda_var = 1:
  `cars_final` (tau_a 0.025, k-means refresh every epoch; `configs/ksub_maskcon_new_final.yaml`) and `cifar_best` (tau_a 0.05, EMA prototypes;
  `sub_var_coarse01` of `configs/ksub_cifar100.yaml`).
- **Choice on val, fixed before any result, per subset:** highest mean val ACC own; within one seed std -> `cifar_best` (simpler: no refresh).
  Only the winner and frozen DINOv3-L are scored on test.

## ksub, unknown K (milestone 3; DINOv3-L, seeds 0-2)
1. K estimators on val (`scripts/compare_k_estimators.py`): sil_pca50_k25, sil_pca50, sil_full, sil_up, stability, eigengap (k_max 60). The choice
   rule is the one in docs/EXPERIMENT_KSUB.md "K estimators": lowest K err; within one seed std -> lower under share; then higher val ACC own.
2. Test with the chosen estimator: frozen, a1 and a2f (k_over 2, `readout: frozen`). Analysis as in "a2f on test": primary R2 ACC K-hat; secondary
   R5 ARI boot and R4 var ratio; alongside ACC own, K err, ACC oracle K. A difference counts above 2 x the larger seed std.

## Failure analysis (milestone 5)
`scripts/ksub_failures.py` with known and unknown K on both subsets; a BREEDS tab on the results artifact. Diagnostic only.

## Out of scope for now
Generation (DiT at 256 px), Nonliving-26 / Entity-13, patch pooling (docs/EXPERIMENT_CSPEC.md).
