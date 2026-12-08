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
  (docs/EXPERIMENT_CLUSTERING.md settings, unchanged).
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
