# Generation baselines

One diffusion generator per dataset, trained identically under a ladder of conditioning signals. Only the conditioning changes, so
differences in G1-G7 and B1-B6 can be attributed to the subclass signal (docs/PLAN.md A6, tier 3). Published generative methods run beside it
as reference points, in separate, labelled tables.

## Prerequisites (before any generator)

| ID | Task | Why |
|---|---|---|
| G-0a | Decided 18 Nov 2026: Stanford Cars generation uses `maskcon_new` (8 body types / 196 classes), as the representation workstream | The suite was validated on `make` (189) only |
| G-0b | Retrain the evaluator classifiers (196-way fine, 8-way coarse), rebuild the episodes and re-run controls C1-C6 on `maskcon_new`; the same for CIFAR-100 | Every metric must be re-validated on each benchmark before a method is scored |
| G-0c | Pilot the MONAI latent UNet with coarse-only conditioning: throughput, DDIM steps, copying (G7) and FID against training steps; choose the autoencoder (own AutoencoderKL or frozen SD-VAE) | Sets one fixed training budget, equal for every variant |

## G-0b: re-validating the metrics

The evaluation scripts take the label scheme from their config (`labels:`). Outputs of the data config's own scheme keep their paths
(`make` on Stanford Cars, `cifar100` on CIFAR-100); another scheme on the same images gets a suffix (`lsgen.data.labels.suffix`), so the
validated `make` results are not overwritten:

| Output | Stanford Cars, `maskcon_new` | CIFAR-100 |
|---|---|---|
| evaluators | `<derived>/evaluators_maskcon_new/{fine,make}/`, `reports/evaluator_maskcon_new_{fine,make}.json` | `<derived>/evaluators/{fine,make}/`, `reports/cifar100/evaluator_{fine,make}.json` |
| episodes | `data/episodes_maskcon_new/`, `reports/episodes_maskcon_new.md` | `data/cifar100/episodes/`, `reports/cifar100/episodes.md` |
| controls | `<derived>/controls_maskcon_new/` | `<derived>/controls/` |
| control scores | `reports/generation_maskcon_new/` | `reports/cifar100/generation/` |
| controls x metrics | `reports/metric_validation_maskcon_new.{csv,md,png}` | `reports/cifar100/metric_validation.{csv,md,png}` |

The metric list, expected failures and margin are the ones in `configs/metric_validation.yaml`, fixed for Stanford Cars `make` and not
changed per benchmark. "make" in the metric names means the coarse class (body type, superclass).

Differences from Stanford Cars `make`, all fixed before the first run:
- `maskcon_new`: conflicting images are `data/splits/exclude_maskcon_new.txt` (docs/DATA.md); near-duplicate tables for S x T as for `make`.
- CIFAR-100: evaluators see the 32 px images upsampled to 224 (bicubic, the same for generated images; ConvNeXt-T downsamples 32x) and train
  for 15 epochs; S x T near-duplicates come from `duplicates_all.csv` at SSCD >= 0.75 or exact copies; Inception features are added to the
  cache for G1. Every class has 450 train images minus exclusions, so G4's "rare" quartile is not meaningful on CIFAR-100 (docs/DATA_CIFAR100.md).

Run order (per benchmark; `BENCH=_maskcon_new` or `BENCH=_cifar100`):

| Step | Command | Node |
|---|---|---|
| CIFAR-100 Inception features | `CONFIG=configs/features_cifar100.yaml sbatch slurm/extract_features.sh` | GPU |
| evaluators | `CONFIG=configs/classifier$BENCH.yaml sbatch slurm/train_eval_classifier.sh` | GPU |
| episodes | `python scripts/build_episodes.py --config configs/episodes$BENCH.yaml` | CPU |
| controls + scores | `BENCH=$BENCH sbatch slurm/eval_controls.sh` (after evaluators and episodes) | GPU |
| controls x metrics | `python scripts/metric_validation.py --config configs/eval_generation$BENCH.yaml` | CPU |

## G-0c: generator pilot

Generator (`lsgen/methods/gen/ldm.py`): a frozen autoencoder, a MONAI `DiffusionModelUNet` on its latents with one class-label embedding
(label `n_classes` = null label for classifier-free guidance, dropped with p = 0.1), epsilon prediction on a 1000-step scaled-linear
schedule, EMA weights, DDIM sampling (eta = 0) with guidance w. The pilot conditions on the coarse class only; later variants change only the
label. Training sees images and coarse labels only (the train images and their flips, encoded once). Use case A sets are drawn with coarse
labels in train prevalence. Settings: `configs/gen_pilot_maskcon_new.yaml`, `configs/gen_pilot_cifar100.yaml`.

| | Stanford Cars `maskcon_new` | CIFAR-100 |
|---|---|---|
| images | `bbox15` 128 px | native 32 px |
| SD-VAE (`stabilityai/sd-vae-ft-ema`, frozen) | 128 px, f = 8 -> 16 x 16 x 4 | upsampled to 64 px, f = 8 -> 8 x 8 x 4 |
| own AutoencoderKL (train split; L1 + LPIPS + KL, PatchGAN after 30k steps) | f = 8 -> 16 x 16 x 4, LPIPS-AlexNet | f = 4 -> 8 x 8 x 4, LPIPS-VGG |
| UNet | channels 128 / 256 / 512, attention at the two lower levels, 2 res blocks | same |
| pilot | 200k steps, batch 128; checkpoints at 10k, 25k, 50k, 100k, 150k, 200k; DDIM 25 / 50 / 100 / 250; w = 1.5; 5,000 samples | same |

Everything is scored against **val** (method.json `reference_split: val`; G4/G5/G7 still use train), never test. Cars val has ~800
images, so its FID is biased upwards: rows are compared with each other, and KID (unbiased) is the deciding number.

Decision rules, fixed before the first run:
1. **Autoencoder**: the SD-VAE, unless the own autoencoder is better on both the reconstruction KID against val and the fine evaluator's
   accuracy on reconstructions (E1; how much subclass detail survives the autoencoder). The fine-accuracy drop from real val to
   reconstructions is also the ceiling on what any variant can show in G3 / G4.
2. **Budget** (training steps, the same for every variant and seed): the earliest checkpoint after which val KID at DDIM 250 improves by less
   than 10% at the next checkpoint, provided G7 copies stay within 0.05 of the real val rate (`G7 copies, real val`). If copying rises
   first, the last checkpoint before it rises.
3. **DDIM steps**: the fewest steps whose val KID at the chosen checkpoint is within 10% of DDIM 250.

Run order (per benchmark; `BENCH=_maskcon_new` or `BENCH=_cifar100`):

| Step | Command | Node |
|---|---|---|
| own autoencoder, val reconstructions of both, scores | `BENCH=$BENCH sbatch slurm/autoencoders.sh` | GPU |
| autoencoder table | `python scripts/summarize_pilot.py --config configs/gen_pilot$BENCH.yaml` | CPU |
| set `ldm.autoencoder` (and `ldm.name`) by rule 1, then train, sample every checkpoint, score, summarise | `BENCH=$BENCH sbatch slurm/gen_pilot.sh` | GPU |

Outputs: `<derived>/autoencoders[_<labels>]/own/`, `<derived>/generation[_<labels>]/{recon_<ae>, <run>/step_*.pt, <run>/step*_ddim*}/`;
scores in `<reports_root>/generation[_<labels>]/`, summary `<run>_pilot.{md,csv,png}`.

### G-0c results (21 Nov 2026; val only, seed 0)

Full tables: `reports/generation_maskcon_new/pilot_coarse_sd_vae_pilot.md`, `reports/cifar100/generation/pilot_coarse_sd_vae_pilot.md`.
The rules above were applied unchanged.

| | Stanford Cars `maskcon_new` | CIFAR-100 |
|---|---|---|
| reconstruction KID, own / SD-VAE | 0.0084 / **0.0051** | **0.0072** / 0.0130 |
| fine acc. on reconstructions, own / SD-VAE (real val) | 0.54 / **0.69** (0.85) | 0.61 / **0.72** (0.89) |
| rule 1: autoencoder | **SD-VAE** (better on both) | **SD-VAE** (own wins KID only) |
| val KID at DDIM 250 by checkpoint (10k, 25k, 50k, 100k, 150k, 200k) | .0377 .0217 **.0160** .0173 .0176 .0159 | .0328 .0268 .0229 .0194 **.0174** .0163 |
| G7 copies (real val rate) at those checkpoints | .002 .013 **.033** .097 .234 .391 (0.134) | .60 .59 .60 .60 **.60** .60 (0.71) |
| rule 2: budget | **50k steps** (0.40 GPU-h) | **150k steps** (1.19 GPU-h) |
| rule 3: DDIM steps (KID at the budget, 25 / 50 / 100 / 250) | **25** (.0148 .0146 .0151 .0160) | **25** (.0151 .0159 .0167 .0174) |

Throughput: 64M-parameter UNet, ~4,400 training images/s (batch 128, bf16); 5,000 samples take 42 s (Cars) / 10 s (CIFAR-100)
at DDIM 25. Guidance w = 1.5 throughout (not part of the pilot).

Observations (not used by the rules):
- The autoencoder caps subclass fidelity: the fine evaluator loses 16-17 points on SD-VAE reconstructions of real images on both benchmarks.
  Any generator's E1 / G4 is bounded by this.
- Cars memorises with training: G7 copies cross the real-val rate between 100k and 150k steps (7.3k train images), while G4 coverage keeps
  rising (0.53 at 50k, 0.81 at 200k). Past the budget, coverage and copying grow together.
- The coarse-only generator at the budget is weak relative to the controls: on Cars G3 TV 0.27 (C3 control 0.07 on test) and G5 excess
  KID 3.3 (C4 prototype-collapse control 2.1). CIFAR-100 is still improving at 200k; its budget is set by the 10% rule, not convergence.

## Generation ladder

Each rung is one config `configs/gen_<rung>_<benchmark>.yaml`, a copy of `gen_coarse_*` that changes only the conditioning label: the
G-0c budget (Cars 50k steps, CIFAR-100 150k), SD-VAE, DDIM 25, w = 1.5, seeds 0, 1, 2, a use-case-A set of about the test size, scored once
on test. `RUNG=<rung> BENCH=$BENCH sbatch slurm/generate.sh` trains every seed, samples, scores and runs `scripts/summarize_generation.py`
(`<reports_root>/generation[_<labels>]/<rung>.md`: mean and sd over seeds, per seed, links to figures).

Every use-case-A evaluation also writes figures next to the scores (`lsgen/eval/sample_plots.py`, descriptive only): `samples.png` (samples
by requested coarse class), `nearest_real.png` (random samples next to their nearest train image in CLIP-L space, captioned with the fine
evaluator's prediction and the neighbour's true class), `embedding.png` (UMAP / t-SNE of CLIP-L: the generated images among the real
reference images, and the generated set alone), and `g7_nn_grid.png` (the 64 samples closest to a train image in SSCD space).

| Rung | Conditioning | Status |
|---|---|---|
| coarse | coarse class only (lower bound) | done, 21 Nov 2026 (below) |
| cluster_dinov3_{large,base} | coarse + cluster id: frozen DINOv3-L / -B k-means within each class, true K_c ("uses K") | done 22 Nov 2026 |
| cluster_dinov3_{large,base}_khat | the same with the label-free K-hat per class (coarse labels only) | done 22 Nov 2026 |
| oracle | fine class (upper bound; uses fine labels) | done 22 Nov 2026 |
| DiT rungs | coarse, oracle, frozen DINOv3-L clusters (true K, K-hat) on DiT-B/2 | done 30 Nov / 3 Dec 2026 (below, DiT) |
| DiT encoder comparison | DiT cluster rungs from SimCLR, DINOv3-B and ksub clusters (true K) | done 5 Dec 2026 (below) |
| DiT guidance sweep | w in {1, 1.5, 2, 3, 4} on the trained coarse, SimCLR, DINOv3-L, ksub and oracle checkpoints (val) | done 7 Dec 2026: w* = 1 by the rule (below) |
| next | geosub clusters; support tokens (IP-Adapter-style) for use case B | to do |
| to revisit | embedding-conditioned (RCG-style) and global-cluster (Self-Guided Diffusion) rungs; see the note below | idea, not planned |

Cluster rungs (`conditioning` in the config): one label per (coarse class, cluster) pair (`condition_labels`), read from a per-image
cluster file; the generator and its budget are unchanged. Cluster files are the frozen runs of `scripts/train_ksub.py`
(`<derived_root>/ksub_clusters/ksub_frozen<tag>_s<seed>.csv`: k-means on the frozen train features, nearest-centroid assignment, K-hat by
`estimate_k`, k_max 60); generator seed s uses the clustering of seed s, so the spread over seeds includes the clustering's. DINOv3-L files
exist (ksub runs); DINOv3-B ones come from `configs/ksub_<benchmark>_base_frozen{,_khat}.yaml`. The oracle's label file holds the fine
classes and is written by `scripts/oracle_labels.py` (on the fine-label allow list; training reads only the label file). Use case A
draws labels in train prevalence, so clusters in proportion to their train size within each class; samples.csv carries the requested
coarse class, cluster and `group` (G6). For the oracle, the evaluator also reports E1 (fine accuracy on the samples against the requested
fine class). Train label counts (seed 0): Cars 196 (true K) / 192 (K-hat, DINOv3-L), CIFAR-100 100 / 143.

Note to revisit (7 Dec 2026, not planned yet):
- **Self-Guided Diffusion** (Hu et al., CVPR 2023) is the nearest published work to the cluster rungs: CFG on self-supervised cluster ids,
  but clustered over the whole dataset (no coarse class, one global K) and scored by FID only. As a rung: frozen DINOv3-L k-means over all
  train images at matched total K (196), no coarse label, on DiT; tests whether the coarse-then-cluster hierarchy matters. Check the
  paper's details before citing or reproducing it.
- **Embedding-conditioned (RCG-style, Li, Katabi & He 2024; docs/PLAN.md A6 tier 3)**: DiT with `y_embedder` replaced by a linear map of the
  frozen DINOv3-L embedding plus the coarse embedding (dropped together, p = 0.1, for CFG), as a subclass in `lsgen/` (external/DiT unchanged).
  Use case A needs sampled embeddings: main arm a small coarse-conditioned embedding generator (no K at all: tests whether the K
  bottleneck exists for generation); control arm real train embeddings (instance conditioning, watch G7). Open before building: CAS
  subclass and G6 need a group per sample; proposed: the train cluster of the conditioning embedding (K used for scoring only).

### Coarse rung results (21 Nov 2026, test, 3 seeds; conflicting images excluded as in every split)

Mean (sd over seeds); full tables in `reports/generation_maskcon_new/coarse.md` and `reports/cifar100/generation/coarse.md`.

| | G1 FID | G1 recall | G2 coarse acc | G3 TV | G4 covered | G5 excess KID | G5 cov. ratio | G7 copies (real) |
|---|---|---|---|---|---|---|---|---|
| Cars maskcon_new | 22.5 (0.4) | 0.42 | 0.72 | 0.265 | 0.68 | 3.09 | 0.009 | 0.031 (0.130) |
| CIFAR-100 | 28.8 (0.3) | 0.57 | 0.71 | 0.134 | 0.98 | 0.94 | 0.47 | 0.54 (0.72) |

Seed sd is small (FID 0.3 to 0.4, G3 TV 0.004), so rung differences of a few points are resolvable. On Cars the generated set forms its
own region of CLIP-L space, apart from the real images (`embedding.png`), and its within-subclass variation is worse than the C4
prototype-collapse control (excess KID 3.09 vs 2.09): subclass metrics on Cars measure conditioning on top of a large realism gap. On
CIFAR-100 the generated set overlaps the real one, and G5 is clearly better than C4 (0.94 vs 2.50).

### Frozen DINOv3 cluster and oracle rungs (22 Nov 2026, test, 3 seeds; conflicting images excluded)

Mean over seeds (sd in `reports/generation_maskcon_new/<rung>.md`, `reports/cifar100/generation/<rung>.md`).

| | rung | labels | FID | recall | G3 TV | G4 covered | G4 rare | G5 excess KID | G6 purity | G7 copies (real) | E1 fine acc (real val) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Cars | coarse | 8 | 22.5 | 0.42 | 0.265 | 0.68 | 0.58 | 3.09 | | 0.031 (0.130) | |
| Cars | DINOv3-B K-hat | 228 | 21.2 | 0.48 | 0.143 | 0.95 | 0.93 | 2.81 | 0.62 | 0.165 | |
| Cars | DINOv3-B true K | 196 | 20.9 | 0.48 | 0.151 | 0.94 | 0.93 | 2.83 | 0.61 | 0.154 | |
| Cars | DINOv3-L K-hat | 201 | 21.1 | 0.48 | 0.149 | 0.95 | 0.89 | 2.81 | 0.62 | 0.152 | |
| Cars | DINOv3-L true K | 196 | 21.2 | 0.48 | 0.148 | 0.95 | 0.91 | 2.80 | 0.63 | 0.162 | |
| Cars | oracle | 196 | 21.2 | 0.49 | 0.130 | 0.97 | 0.94 | 2.82 | 0.70 | 0.164 | 0.54 (0.85) |
| CIFAR-100 | coarse | 20 | 28.8 | 0.57 | 0.134 | 0.98 | | 0.94 | | 0.54 (0.72) | |
| CIFAR-100 | DINOv3-B K-hat | 111 | 27.1 | 0.60 | 0.077 | 1.00 | | 0.88 | 0.75 | 0.56 | |
| CIFAR-100 | DINOv3-B true K | 100 | 27.2 | 0.61 | 0.079 | 1.00 | | 0.87 | 0.78 | 0.55 | |
| CIFAR-100 | DINOv3-L K-hat | 143 | 27.2 | 0.60 | 0.077 | 1.00 | | 0.88 | 0.75 | 0.56 | |
| CIFAR-100 | DINOv3-L true K | 100 | 27.3 | 0.60 | 0.080 | 1.00 | | 0.88 | 0.79 | 0.55 | |
| CIFAR-100 | oracle | 100 | 27.4 | 0.60 | 0.076 | 1.00 | | 0.88 | 0.80 | 0.55 | 0.64 (0.89) |

- DINOv3-B and DINOv3-L, true K and K-hat, give the same generation: every metric within ~0.01 (seed sd up to 0.008), on both
  benchmarks, although the two encoders' K-hat differs (labels, mean over seeds: Cars 228 B / 201 L, CIFAR-100 111 B / 143 L). The
  finer Cars split of DINOv3-B leaves fewer real subclasses unmatched in G6 (0.75 vs 2.4 of 196) at slightly higher copying (G7 0.165).
- Any subclass label helps a lot over coarse-only (Cars G3 TV halves, G4 coverage 0.68 -> 0.95), and frozen DINOv3-L clusters, even with
  K-hat, are almost as good as the fine labels: the cluster-to-oracle gap is small (Cars G3 TV 0.148 vs 0.130, G6 purity 0.63 vs 0.70;
  none on CIFAR-100).
- The generator, not the subclass signal, bounds the ladder: with the true fine class requested, the fine evaluator recognises it in
  54% of Cars samples (85% on real val) and 64% on CIFAR-100 (89%); Cars G5 stays at 2.8 (C4 prototype-collapse control 2.09), and the
  oracle's samples still occupy their own region of CLIP-L space (`embedding.png`). Better encoders (ksub, geosub) can only move the
  narrow cluster-to-oracle gap at this generator.
- Finer labels raise copying on Cars (G7 0.03 -> 0.15-0.16, above the real rate 0.13; ~35 train images per label, some clusters of 2-6).

## CAS added to use case A (26 Nov 2026)

Classification Accuracy Score (docs/METRICS.md): a linear probe on CLIP-L fit on the generated set only, tested on real test images;
`cas_coarse` on the requested coarse class, `cas_sub` on the requested group (cluster / fine class / coarse class), its groups matched
one-to-one to the real fine classes within each coarse class. `cas_real_train.csv` is the ceiling (the same probe on real train).
Registered before its first run in `configs/metric_validation.yaml`: CAS subclass must fail for C4 and C5. The use-case-A controls now
record the fine class of each source image as `group` (so G6 and CAS sub are computed for them too).

| Step | Command | Node |
|---|---|---|
| controls rebuilt and re-scored | `BENCH=$BENCH sbatch slurm/eval_controls.sh` | GPU |
| controls x metrics (must show CAS subclass `ok` for C4, C5) | `python scripts/metric_validation.py --config configs/eval_generation$BENCH.yaml` | CPU |
| finished rungs re-scored and re-summarised (sets are not regenerated) | `BENCH=$BENCH sbatch slurm/rescore_generation.sh` | GPU |

### CAS validation and real-image ceilings (17 Dec 2026, test; conflicting images excluded)

**CAS passes on every benchmark:** CAS subclass falls clearly below real images (C2) for one image per subclass (C4) and for the largest subclass
only (C5). C2 / C4 / C5: Cars make .909 / .632 / .554, Cars `maskcon_new` .850 / .528 / .074, CIFAR-100 .815 / .501 / .192, Living-17
.875 / .723 / .254, Entity-30 .880 / .719 / .125. It does not see wrong subclass proportions (C3), as expected.

**Ceilings** (rule in docs/METRICS.md; use case A; BREEDS has no episodes, so no use case B):

| metric | Cars make | Cars `maskcon_new` | CIFAR-100 | Living-17 | Entity-30 |
|---|---|---|---|---|---|
| G1 FID (lower) | 2.78 | 2.81 | 6.03 | 13.3 | 7.03 |
| G1 KID (lower) | .000 | .000 | .000 | .000 | .000 |
| G1 recall | .792 | .791 | .775 | .773 | .771 |
| G2 coarse acc | .877 | .855 | .935 | .982 | .944 |
| G2 prevalence TV (lower) | .026 | .029 | .011 | .014 | .009 |
| G3 TV (lower) | .019 | .049 | .023 | .044 | .031 |
| G3 KL (lower) | .002 | .008 | .002 | .007 | .004 |
| G4 covered / rare | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| G5 excess KID (lower) | .019 | .005 | -.004 | -.105 | -.111 |
| G5 coverage ratio | 1.03 | 1.03 | 1.01 | 1.10 | 1.10 |
| G6 purity | .960 | .892 | .927 | .905 | .920 |
| G6 matched KID (lower) | .015 | .007 | -.006 | -.001 | .004 |
| CAS coarse | .936 | .916 | .898 | .974 | .934 |
| CAS subclass | .923 | .873 | .832 | .862 | .868 |
| E1 fine acc, B1 hit rate | .859 | .849 | .884 | .895 | .881 |
| G7 copies (reference, not a bound) | .136 | .134 | .714 | .036 | .034 |
| B2 KID vs T (lower) / coverage | .000 / .678 | .002 / .687 | .003 / .385 | | |
| B3 ratio to S (reference 1) | 1.00 | 1.01 | 1.00 | | |
| B4 diversity ratio (reference 1) | 1.03 | 1.02 | 1.00 | | |

- **G3 cannot judge subclass proportions on BREEDS, and hardly on CIFAR-100.** On Living-17 the uniform control C3 is MISSED for G3 TV (.052 vs
  .044) and KL: the classes are nearly balanced. Entity-30 passes by the rule (.051 vs .031), but real train images score worse than C3 there
  (C0 .059, C1 .056), so the pass is not evidence; on CIFAR-100 C3 (.036) is close to C1 (.032). G3 still catches a collapse to one
  subclass (C5 .42-.93) on every benchmark. Use CAS subclass as the primary metric on BREEDS.
- **On BREEDS real test images differ from real train images.** C2 (test against test) beats the train-against-test reference of G5 (-.10 to -.11,
  coverage ratio 1.10). A generator that learns the train distribution reaches C0: excess KID -.009 / -.004, coverage ratio 1.01 / 1.00.
  C2 also beats C0 on CAS subclass (.875 vs .862, .880 vs .868), with half the images.
- FID ceilings are not comparable across benchmarks (different numbers of test images).
- **DiT-B/2 oracle on Cars `maskcon_new` against the ceiling:** close on G2 (.847), G3 TV (.056), G4 and G6 purity (.89); short on E1 (.81), CAS
  subclass (.747 vs .873); far on FID (11.9 vs 2.8), recall (.41 vs .79) and G5 (1.03 vs .005, coverage ratio .27 vs 1.03). With perfect
  labels, what is missing is realism and variation within the subclass.

**CIFAR-100 rungs rescored with CAS** (UNet, test, 3 seeds, mean (sd); same samples as 22 Nov 2026, the other metrics are unchanged):

| rung | labels | CAS subclass | CAS coarse | G3 TV |
|---|---|---|---|---|
| coarse | 20 | .181 (.001) | .762 (.006) | .134 |
| DINOv3-L K-hat | 143 | .559 (.005) | .795 (.009) | .077 |
| DINOv3-B K-hat | 111 | .586 (.006) | .801 (.006) | .077 |
| DINOv3-B true K | 100 | .628 (.004) | .786 (.005) | .079 |
| DINOv3-L true K | 100 | .637 (.007) | .789 (.003) | .080 |
| oracle | 100 | .655 (.010) | .785 (.004) | .076 |
| ceiling (C0) | | .832 | .898 | .023 (C2) |

- **The generator is the main limit on CIFAR-100.** Of the .195 gap between DINOv3-L true K and the ceiling, .177 remains with the fine labels and
  only .018 (about 2 seed sds) comes from the cluster labels. The coarse rung cannot exceed about .20 (one group per coarse class, 5 subclasses).
- **K-hat costs .04-.08 CAS subclass**, more for DINOv3-L, whose K-hat is further from 100. G3 TV does not show it (.076-.080 on all labelled rungs). Part of
  the cost is the scoring rule: surplus clusters stay unmatched and their predictions count as errors. This qualifies the 22 Nov reading that
  true K and K-hat generate alike.

## Generator backbones from the literature (official code)

Results of all generators in one place: [reports/generation_baselines.md](../reports/generation_baselines.md).

The ladder shows that the generator, not the subclass signal, is the bound (oracle E1 0.54 on Cars vs 0.85 real). Stronger published
generators are run with their **official implementations**, pinned as git submodules in `external/` and not modified: our code only writes
the training data in each repo's format, launches its training script, and samples with its own model and sampler code using our labels
(use case A needs labels in train prevalence; the official sample scripts draw them uniformly). The conditioning labels, the evaluation and
the G-0c budget rules are the ladder's. The official scripts take 256 / 512 px only: on Stanford Cars `maskcon_new` they train on the `bbox15_256` crops and their samples
are resized to the scored 128 px. CIFAR-100 (32 px) needs 8x upsampling; left out on 26 Nov 2026, prepared on 30 Dec 2026 (below).
Resolution therefore differs from the 128 px UNet ladder; recorded as `train_image_size` in method.json.

| Backbone | Official code | What it trains | Extra pretrained parts (`uses`) | Status |
|---|---|---|---|---|
| DiT-B/2 (Peebles & Xie 2023) | `external/DiT` (facebookresearch/DiT `ed81ce2`, CC-BY-NC 4.0) | DiT on SD-VAE latents (32 x 32 x 4), epsilon + learned sigma, 1000-step linear schedule, label dropout 0.1, EMA, AdamW 1e-4, batch 256, fp32/TF32 | sd_vae | pilot 29 Nov 2026; coarse and oracle rungs 30 Nov 2026; frozen DINOv3-L cluster rungs next |
| SiT-B/2 + REPA (Yu et al. 2025) | `external/REPA` (sihyun-yu/REPA `67f7145`, MIT) | SiT (velocity, linear path) + alignment of block-8 tokens to frozen DINOv2-B; `--proj-coeff 0` is plain SiT from the same code | sd_vae, dinov2_b | coarse pilot done 30 Dec 2026 (val, seed 0; below, REPA) |
| RCG (Li, Katabi & He 2024) | `external/rcg` (LTH14/rcg `0c4433c`, MIT) | a diffusion MLP (RDM) samples a MoCo v3 embedding given the label; DiT-B/2 conditioned on the embedding only (adaLN), on SD-VAE latents | sd_vae, mocov3_b | coarse pilot done 18 Dec 2026 (val, seed 0; below, RCG); label check done 29 Dec 2026: the MoCo v3 embedding carries too little body type; coarse rung on test prepared; DINOv3-L variant below |
| RAE (Zheng et al. 2025) | bytetriper/RAE (`a4d18c4`, MIT) | DiT-DH on frozen DINOv2-B (registers) features, 16 x 16 x 768; released ImageNet ViT-XL decoder and normalisation statistics | dinov2_b_reg, rae_decoder (ImageNet) | after REPA |

None of the extra encoders is an evaluator; DINOv2 is not the DINOv3 of the cluster methods. Per backbone: a pilot on coarse labels against
val sets its own budget and DDIM steps with the G-0c rules 2 and 3, then the coarse and oracle rungs on test (3 seeds), then the cluster
rungs if the oracle's E1 rises.

### DiT

`scripts/train_dit.py` writes the train split as an ImageFolder (`lsgen.methods.gen.ldm.write_imagefolder`: symlinks to the 256 px crops,
conflicting images excluded, one folder per conditioning label) and `labels.json`, then runs DiT's `train.py` unchanged through `torchrun`
for the whole epochs that reach `dit.steps` (checkpoints every `dit.ckpt_every`). `scripts/sample_dit.py` loads the EMA weights into DiT's
model and samples with DiT's `ddim_sample_loop` and `forward_with_cfg` (guidance 1.5, applied to the first 3 latent channels as published),
decodes with the SD-VAE and resizes to 128 px. Pilot: `configs/gen_dit_pilot_maskcon_new.yaml` (150k steps, checkpoints every 25k, DDIM
25 / 50 / 100 / 250, 5,000 samples, val).

| Step | Command | Node |
|---|---|---|
| train (one 24 h job; DiT has no resume: check `Train Steps/Sec` in `<run>/results/<index>-DiT-B-2/log.txt`, 150k steps need >= 1.8; 1 GPU gave 0.63, so 4 GPUs by DiT's own DDP, global batch 256 unchanged) | `CONFIG=configs/gen_dit_pilot_maskcon_new.yaml sbatch slurm/train_dit.sh` | GPU |
| sample every checkpoint, score against val, pilot summary | `CONFIG=configs/gen_dit_pilot_maskcon_new.yaml sbatch --dependency=afterok:<train job> slurm/sample_dit.sh` | GPU |

DiT pilot results (29 Nov 2026; val only, seed 0; `reports/generation_maskcon_new/dit_pilot_coarse_pilot.md`; train git `afbcdcd`/`c992ad8`,
sampling and scores `04073f7`). Conflicting images excluded (Cars `maskcon_new`: 98 / 12 / 101 train / val / test). The G-0c rules were applied unchanged:
- **Rule 2, budget: 75k steps** (8.7 h on 4 GPUs). Val KID at DDIM 250 by checkpoint (25k ... 150k): .549 .0096 **.0058** .0081 .0097 .0108;
  .0096 -> .0058 is a 39% gain, then KID rises. G7 copies at 75k: .047 (real val .134); they grow with training (.021 at 50k, .063 at 150k).
- **Rule 3, DDIM steps: 25.** KID at 75k for 25 / 50 / 100 / 250 steps: .0060 .0055 .0050 .0058; 25 is within 10% of 250.
- The 25k checkpoint is degenerate at every DDIM setting (FID ~420, recall 0), most likely DiT's EMA (decay 0.9999) still carrying the
  initialisation; not checked further, it does not affect the rules.

Against the UNet pilot at its own budget (50k steps, DDIM 25, the same val reference):

| | G1 FID / KID | G1 recall | G2 coarse acc | G3 TV | G4 covered | G5 excess KID / coverage ratio | G7 copies | CAS coarse / subclass |
|---|---|---|---|---|---|---|---|---|
| UNet (MONAI, 64M) | 40.3 / .0148 | .548 | .722 | .277 | .519 | 3.24 / .29 | .029 | - |
| DiT-B/2 | **27.6 / .0060** | **.573** | **.795** | **.262** | **.628** | **1.48 / .76** | .035 | .804 / .072 |

- DiT is the better generator on every G metric, most of all in within-subclass variation (G5) and subclass coverage (G4). G3 barely moves:
  with coarse labels only it is not expected to. E1 is only scored on the oracle rung.
- Past the budget it behaves like the UNet: KID and recall worsen (recall .39 at 150k) while copying grows.

Rungs (`configs/gen_dit_{coarse,oracle}_maskcon_new.yaml`: the pilot settings with 75k steps, one checkpoint, DDIM 25, 8,000 samples, test,
seeds 0-2). Each seed trains in its own job (`SEED`; ~9 h, three in one 24 h job would not fit); `sample_dit.sh` then samples, scores and
summarises all seeds (`reports/generation_maskcon_new/dit_<rung>.md`). Cluster rungs follow only if the oracle's E1 rises above the UNet's 0.54.

| Step | Command | Node |
|---|---|---|
| train, per rung and seed | `CONFIG=configs/gen_dit_<rung>_maskcon_new.yaml SEED=<s> sbatch slurm/train_dit.sh` | 4 GPUs |
| sample, score on test, rung summary | `CONFIG=configs/gen_dit_<rung>_maskcon_new.yaml sbatch --dependency=afterok:<the 3 jobs> slurm/sample_dit.sh` | GPU |

DiT coarse and oracle rungs (30 Nov 2026; test, 3 seeds; git `7d92fbc` for training, sampling and scores; tables
`reports/generation_maskcon_new/dit_{coarse,oracle}.md`). Conflicting images excluded (Cars `maskcon_new`: 98 / 12 / 101 train / val / test).
Mean over seeds (seed sd at most 0.008, except G4 covered on the coarse rung, 0.04); UNet rungs of the same name for comparison.

| | G1 FID / KID | G1 recall | G2 coarse acc | G3 TV | G4 covered / rare | G5 excess KID / cov. ratio | G6 purity | G7 copies (real) | CAS coarse / subclass (real train) | E1 fine acc (real val) |
|---|---|---|---|---|---|---|---|---|---|---|
| UNet coarse | 22.5 / .0158 | .419 | .720 | .265 | .68 / .58 | 3.09 / .009 | | .031 (.130) | | |
| DiT coarse | **11.1 / .0063** | .450 | .803 | .253 | .78 / .72 | 1.47 / .106 | | .038 | .807 / .067 (.873) | |
| UNet oracle | 21.2 / .0146 | .485 | .720 | .130 | .97 / .94 | 2.82 / .017 | .70 | .164 | | .54 (.85) |
| DiT oracle | **11.9 / .0068** | .414 | .847 | **.056** | **1.00 / 1.00** | **1.03 / .274** | **.89** | .115 | .866 / .747 | **.81** (.85) |

- The oracle's E1 rises from 0.54 to 0.81 (real val 0.85), above the bar set for the cluster rungs, so they run on DiT. Its G3 TV (0.056) is
  close to the C2 real-test floor (0.049), and G5 (1.03) is now better than the C4 prototype-collapse control (2.09).
- The coarse-to-oracle gap is wide on DiT (G3 TV 0.253 -> 0.056, CAS subclass 0.07 -> 0.75; UNet 0.265 -> 0.130): room for cluster labels
  to differ.
- Copying stays below the real rate on both rungs (oracle 0.115 vs 0.130; the UNet oracle was above it, 0.164). Recall falls from coarse to
  oracle on DiT (0.450 -> 0.414), while it rose on the UNet.
- Not like for like with the UNet in resolution (DiT trains at 256 px, samples resized to 128) or cost (~8.7 h on 4 GPUs per seed vs 0.4 GPU-h).

DiT frozen DINOv3-L cluster rungs (3 Dec 2026; test, seeds 0-2; `configs/gen_dit_cluster_dinov3_large{,_khat}_maskcon_new.yaml`, the UNet
rungs' cluster files; training git `12b2a23`, sampling and scores `be67263`-dirty; `reports/generation_maskcon_new/dit_cluster_dinov3_large{,_khat}.md`).
Conflicting images excluded (98 / 12 / 101). Label ACC = Hungarian ACC of the train cluster file against the fine classes, macro over classes
with K_c >= 2 (the quality of the conditioning labels; evaluation only).

| | label ACC (train) | G1 FID | G1 recall | G2 coarse acc | G3 TV | G4 covered / rare | G5 cov. ratio | G6 purity | G6 unmatched real | G7 copies | CAS subclass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DiT coarse | | **11.1** | **.450** | .803 | .253 | .78 / .72 | .106 | | | .038 | .067 |
| DiT DINOv3-L K-hat | .720 | 11.7 | .418 | .852 | .096 ± .012 | .99 / .99 | .272 | .775 ± .032 | 2.4 | .109 | .618 ± .027 |
| DiT DINOv3-L true K | .794 | 11.9 | .411 | .851 | .084 ± .002 | 1.00 / .99 | .277 | .805 ± .005 | 0.04 | .110 | .662 ± .012 |
| DiT oracle | 1 | 11.9 | .414 | .847 | **.056** | **1.00 / 1.00** | .274 | **.886** | 0 | .115 | **.747** |

- **Frozen clusters close most of the coarse-to-oracle gap on DiT, but a gap remains** (UNet: almost none). Share closed, true K / K-hat: CAS
  subclass 88% / 81%, G3 TV 86% / 79%. The remainder follows the labels: G6 purity 0.805 vs 0.886, and K-hat leaves 2.4 of 196 real
  subclasses unmatched. The stronger generator makes the conditioning labels' quality visible; the UNet's "generator bounds the ladder" no
  longer holds.
- **FID does not see subclass conditioning:** coarse has the best FID and recall; every subclass metric ranks coarse < K-hat < true K < oracle.
- Copying stays below the real rate (0.11 vs 0.13) on every DiT rung.

### RCG (pilot, 16 Dec 2026)

Question: does conditioning the generator on a sampled self-supervised embedding, instead of a label id, help subclass generation? REPA and RAE
change the generator; RCG changes the condition. Two stages: label -> embedding (RDM: 72M-parameter MLP diffusion on the 256-d MoCo v3 ViT-B
projection, standardised per image), embedding -> image (DiT-B/2). **In RCG's code the DiT ignores the class label when it gets an embedding**,
so the label enters only through the RDM and one DiT serves every rung: a coarse / cluster / oracle ladder needs one DiT per seed and one RDM
per rung and seed.

The official code runs unmodified in the `diffusion` env through `lsgen/methods/gen/rcg.py` (stand-ins for modules removed since PyTorch 1.7,
pinned timm 0.3.2). Deviations from the published recipe: an epoch is `ckpt_every` steps on the repeated train split; the ImageNet FID after each
epoch is skipped; TF32 on and global batch 256 for the DiT, as in our DiT runs; `ddim_sample_loop` with guidance 1.5 for the images, as the DiT
pilot. The encoder stays the published MoCo v3 (not an evaluator); a DINOv3 embedding would be our variant, not this baseline.

Pilot: `configs/gen_rcg_pilot_maskcon_new.yaml`, coarse labels, seed 0, val only. Rules, fixed before the run:
1. **RDM budget**, in embedding space (`scripts/select_rdm.py`; checkpoints every 2.5k steps to 25k): G-0c rule 2 with KID between 5,000 sampled
   and the val embeddings, and copies = share of samples closer to a train embedding than 95% of val images are (real val 0.05, limit 0.10). The
   main risk is here: 72M parameters, 7,231 images (a flip changes the embedding by a cosine of only ~0.002, 6 images checked), so it may memorise early.
2. **DiT budget and DDIM steps**: G-0c rules 2 and 3 on val, unchanged (checkpoints every 25k to 150k; DDIM 25 / 50 / 100 / 250).
3. **Compared with** the DiT coarse pilot at its own budget (75k steps, DDIM 25; same val reference, model size and guidance).

Checkpoints and samples go to `out_root` (`/nvme/h/eioannou/lsgen_checkpoints/`), not the derived root: the project volume has 13 GB free.

| Step | Command | Node |
|---|---|---|
| RDM, then DiT (resubmit after a time-out: it resumes) | `CONFIG=configs/gen_rcg_pilot_maskcon_new.yaml sbatch slurm/train_rcg.sh` | 4 GPUs |
| choose the RDM checkpoint, sample, score on val, pilot summary | `CONFIG=configs/gen_rcg_pilot_maskcon_new.yaml sbatch --dependency=afterok:<train job> slurm/sample_rcg.sh` | GPU |

Submitted 16 Dec 2026: train 516310, then 516311 (resumes after the 24 h limit; a100, 0.58 s per DiT step), sampling and scoring 516312 (rtx). A smoke run of
every stage, including the resume, passed first. On a 40 GB A100 the sampler needs `batch_size` 50. 516312 sampled every set, then failed while scoring
(a joblib worker died in a bootstrap); 521843 finished the scoring.

RCG pilot results (18 Dec 2026; val only, seed 0; `reports/generation_maskcon_new/rcg_pilot_coarse_{rdm.csv,pilot.md}`; RDM selection git
`2d99575`-dirty, summary `f3288e1`-dirty). Conflicting images excluded (98 / 12 / 101 train / val / test). The rules were applied unchanged:
- **Rule 1, RDM: 5k steps.** Embedding KID .0061 / .0054 / .0057 at 2.5k / 5k / 7.5k steps (real train against val: .0043). No early memorisation: copies
  .056 at 5k and .070 at 25k (real val .05, limit .10).
- **Rule 2, DiT budget: 50k steps.** Val KID at DDIM 250 (25k ... 150k): .413 **.0049** .0081 .0115 .0136 .0149. G7 copies at 50k .127 (limit .184).
- **Rule 2, DDIM steps: 25.** KID at 50k for 25 / 50 / 100 / 250 steps: .0050 .0048 .0045 .0049; 25 is within 10% of 250.
- **Rule 3**, each pilot at its own budget, DDIM 25:

| | G1 FID / KID | G1 recall | G2 coarse acc | G3 TV | G4 covered | G5 excess KID / cov. ratio | G7 copies (real val .134) | CAS coarse / subclass |
|---|---|---|---|---|---|---|---|---|
| DiT-B/2 coarse (75k) | 27.6 / .0060 | **.573** | **.795** | .262 | **.628** | 1.48 / .76 | **.035** | **.804 / .072** |
| RCG coarse (50k) | **26.0 / .0050** | .514 | .464 | **.245** | .481 | **1.24 / .77** | .120 | .625 / .055 |

- RCG is slightly better on FID / KID and G5 but **often draws another body type than requested** (G2 .464 against .795), copies more, and covers fewer
  subclasses. One seed, so small differences are not resolved. The G2 gap holds at every usable checkpoint and DDIM setting (.455-.479).

**Label check** (`scripts/check_rcg_labels.py`; val, seed 0; run 29 Dec 2026, job 557768). The label reaches the image only through the sampled
embedding, so each stage is tested alone, as macro accuracy over the 8 body types: a linear probe fit on real train embeddings is applied to the real val
embeddings (P_real) and the RDM samples (P_rdm, at the selected 5k checkpoint and at 25k; 1,000 embeddings each, 125 per body type); the coarse evaluator is applied to real val images (I_real), to
DiT images conditioned on the 803 real val embeddings (I_dit) and to the pilot's set (I_rcg = G2). Reading, fixed before the run:
- *Encoder*: P_real < .80 (the label-conditioned DiT's G2): the 256-d MoCo v3 embedding itself carries too little body type.
- *RDM*: P_real - P_rdm > .10: the sampled embeddings do not follow the label. If P_rdm at 25k is higher by > .05, the label-blind KID rule stopped too early.
- *DiT*: P_real - I_dit > .10: the DiT does not draw the body type its embedding carries.
More than one can hold. The probe and the evaluator are different classifiers, so differences below .10 are not read.

| Step | Command | Node |
|---|---|---|
| label check (needs the pilot's checkpoints and samples) | `sbatch slurm/check_rcg_labels.sh` | GPU |

Label check results (29 Dec 2026; val, seed 0, conflicting images excluded; git `bcf47f5`; `reports/generation_maskcon_new/rcg_pilot_coarse_label_check.{csv,json}`):

| P_real | P_rdm, 5k / 25k steps | I_real | I_dit | I_rcg (G2) |
|---|---|---|---|---|
| **.393** | .476 / .449 | .877 | .397 | .464 |

- ***Encoder*: yes.** P_real is .393, far below .80, although the evaluator reads the body type in .877 of the same images. Body types 5 and 6 are almost
  absent from the embedding (probe .035 / .000).
- ***RDM*: no.** Its samples are classified as requested at least as often as real embeddings (.476), and 25k steps is not better than 5k.
- ***DiT*: no.** Its images from real val embeddings show the right body type as often as the probe reads it (.397 against .393).
- So RCG's low G2 comes from its published condition, not from our training of its two stages. Caveat: P_real is a linear probe; a stronger one could read more,
  but I_dit, which does not depend on the probe, agrees.

Decided 29 Dec 2026: the published RCG gets its coarse rung on test only. Its cluster and oracle rungs are not run: an embedding that hardly carries 8 body
types is not expected to carry 196 subclasses (expectation, not tested). The budgets are the pilot's: RDM 5k steps, DiT 50k; 8,000 samples.

**Sampler changed to RCG's own (29 Dec 2026, before any rung was trained or sampled).** The pilot sampled the DiT with the ladder's guided DDIM (guidance 1.5). RCG's
evaluation uses ancestral sampling, 250 steps, and no guidance by default (`--cfg 1.0`), so the published baseline now does too. The pilot's checkpoints are
sampled again this way on val (`configs/gen_rcg_pilot_official_sampler_maskcon_new.yaml`, no training). Fixed before the run: if G-0c rule 2 then chooses another DiT
budget than 50k, the rung is rerun at that budget and the 50k rung is discarded. Training differs from the published recipe in size and budget only: DiT-B/2 (published:
L/2, XL/2), global batch 256 (published: 2,048 on 128 GPUs), steps chosen on val.

| Step | Command | Node |
|---|---|---|
| pilot with RCG's sampler, val | `CONFIG=configs/gen_rcg_pilot_official_sampler_maskcon_new.yaml sbatch slurm/sample_rcg.sh` (its run directory links to the pilot's `dit/`, `rdm/` checkpoints and `labels.json`) | GPU |

| Step | Command | Node |
|---|---|---|
| train, one job per seed | `for s in 0 1 2; do CONFIG=configs/gen_rcg_coarse_maskcon_new.yaml SEED=$s sbatch --parsable slurm/train_rcg.sh; done` | 4 GPUs |
| sample, score on test, rung summary | `CONFIG=configs/gen_rcg_coarse_maskcon_new.yaml sbatch --dependency=afterok:<the 3 jobs> slurm/sample_rcg.sh` | GPU |

### RCG with DINOv3-L (our variant, not the published baseline; prepared 29 Dec 2026)

Question: with an embedding that does carry the body type and subclass (frozen DINOv3-L; test coarse probe .97), does conditioning on a sampled embedding match
or beat conditioning on a label? Only the encoder changes: the CLS token (1024-d, standardised per image as in RCG) replaces the 256-d MoCo v3 projection
in both stages; `lsgen/methods/gen/rcg.py` registers it, external/rcg is unmodified. DINOv3-L is not an evaluator. It keeps the first pilot's guided DDIM, so it
compares with that pilot and with the DiT pilot.

Pilot: `configs/gen_rcg_dinov3_large_pilot_maskcon_new.yaml`, coarse labels, seed 0, val only; the rules of the RCG pilot unchanged, except that the DiT stops at 100k
steps (extended by resuming if val KID still improves by 10% there). Reading, fixed before the run, each pilot at its own budget and DDIM steps:
- **The encoder was the problem** if G2 coarse accuracy is within .05 of the label-conditioned DiT pilot (.795; MoCo v3 RCG .464).
- **It is instance copying** if G7 copies exceed the real val rate (.134) by more than .05: a 1024-d embedding of one image can identify it.
- If the first holds and the second does not, the next step is the cluster rung (RDM conditioned on the DINOv3-L cluster) against the DiT cluster rung with the same clusters.

| Step | Command | Node |
|---|---|---|
| RDM, then DiT (resubmit after a time-out: it resumes) | `CONFIG=configs/gen_rcg_dinov3_large_pilot_maskcon_new.yaml sbatch slurm/train_rcg.sh` | 4 GPUs |
| choose the RDM checkpoint, sample, score on val, pilot summary | `CONFIG=configs/gen_rcg_dinov3_large_pilot_maskcon_new.yaml sbatch --dependency=afterok:<train job> slurm/sample_rcg.sh` | GPU |

Submitted 29 Dec 2026: DINOv3-L pilot 557900 (train) and 557901 (sample); published RCG, coarse rung 557902-557904 (train, seeds 0-2) and 557905 (sample).
Pilot with RCG's sampler: 558108; 557905 also waits for it.

Pilot with RCG's sampler, results (29 Dec 2026; val only, seed 0, conflicting images excluded; git `92716fe`-dirty; `reports/generation_maskcon_new/rcg_pilot_coarse_official_pilot.md`):
val KID .0720 / **.0054** / .0076 / .0100 / .0117 / .0128 at 25k ... 150k, copies at 50k .139 (limit .184). **Rule 2 chooses 50k again**, so the rung keeps its budget.
At 50k: FID 26.7, recall .480, G2 .452, G3 TV .256, G4 .444, CAS .595 / .051. Close to the guided DDIM set (26.0 / .0050, G2 .464): the low G2 does not come from the sampler.

Results (30 Dec 2026; jobs 557900, 557901; val only, seed 0, conflicting images excluded; `reports/generation_maskcon_new/rcg_dinov3_large_pilot_coarse_{rdm.csv,pilot.md}`), rules unchanged:
- **RDM: no checkpoint passes.** Copies are .314 at 2.5k steps and .702 at 17.5k (limit .10), so it memorises from the start; the rule falls back to the first checkpoint, 2.5k.
- **DiT budget 50k, DDIM 25.** Val KID at DDIM 250 (25k ... 100k): .251 **.0291** .0424 .0458; at 50k for 25 / 50 / 100 / 250 steps .0299 .0294 .0305 .0291.
- At that budget: FID 61.4, recall .309, G2 **.753**, G3 TV .199, G4 .876, G5 2.56, G7 copies .007, CAS .776 / .072.
- **The encoder was the problem for the label**: G2 is within .05 of .795, by .008. **Not instance copying** in the images (.007 against .134).
- Both readings formally lead to the cluster rung, but FID is more than twice the MoCo v3 pilot's (26.0) and the RDM memorises, which the readings did not foresee. Not run; to be decided.

### REPA (pilot, prepared 29 Dec 2026)

Question: does aligning the denoiser with DINOv2 features during training give a better generator than DiT at the same size and labels? The official `train.py`
runs unmodified (`scripts/train_repa.py`); sampling uses its model (EMA) and its sampler with our labels (`scripts/sample_repa.py`).

As published: DINOv2-B target at block 8, coefficient 0.5, linear path, v-prediction, AdamW 1e-4, batch 256, fp16, EMA 0.9999, label dropout 0.1, no augmentation,
label table of 1000 entries (its samplers hard-code 1000 as the null label; the entries after n_labels are never used), and the sampling of its evaluation command: SDE,
250 steps, guidance 1.8 except in the noisiest 30%. That guidance was published for SiT-XL/2 on ImageNet.
What differs: SiT-B/2 (an official option, the size of the DiT ladder; the paper's best is XL/2), our images and labels, and a budget set on val.

Pilot: `configs/gen_repa_pilot_maskcon_new.yaml`, coarse labels, seed 0, val only, checkpoints every 25k steps to 150k. Rule, fixed before the run: G-0c rule 2 for the
budget; the sampling steps stay the published 250. Compared with the DiT coarse pilot at its own budget (75k, DDIM 25, guidance 1.5, flips in training as in DiT's code; same val
reference and size). Each method keeps its own recipe, so backbone, sampler, guidance, augmentation and alignment differ together; only a run with `proj_coeff: 0` (plain SiT)
would isolate the alignment.

| Step | Command | Node |
|---|---|---|
| train | `CONFIG=configs/gen_repa_pilot_maskcon_new.yaml sbatch slurm/train_repa.sh` | 4 GPUs |
| sample every checkpoint, score on val, pilot summary | `CONFIG=configs/gen_repa_pilot_maskcon_new.yaml sbatch --dependency=afterok:<train job> slurm/sample_repa.sh` | GPU |

Submitted 29 Dec 2026: 558106 (train, rtx), 558107 (sample and score). 558106 finished (150k steps, 6.4 h); 558107 ran out of GPU memory because `sample_repa.py` left gradients
on (REPA's `generate.py` switches them off; its sampler's last step does not). Fixed 30 Dec 2026, sampling resubmitted (562589).

Results (30 Dec 2026; val only, seed 0, conflicting images excluded; `reports/generation_maskcon_new/repa_pilot_coarse_pilot.md`):

| steps | 25k | **50k** | 75k | 100k | 125k | 150k |
|---|---|---|---|---|---|---|
| KID | .0891 | **.0125** | .0132 | .0090 | .0065 | .0046 |
| G7 copies (limit .184) | 0 | **.165** | .408 | .595 | .706 | .772 |

- **Rule 2 chooses 50k**: KID does not improve at 75k, and every later checkpoint is over the copy limit.
- At 50k: FID 35.3, recall .417, G2 **.876**, G3 TV .290, G4 .784, G5 1.52, CAS .833 / .077. Against the DiT pilot (27.6 / .0060, recall .573, G2 .795, copies .035): the requested body type is drawn more often,
  image quality is worse and copying starts earlier. The later KID gain comes with memorisation. No flips and guidance 1.8 are part of the recipe, so alignment is not shown to be the cause.

Coarse rung on test (30 Dec 2026): `configs/gen_repa_coarse_maskcon_new.yaml`, 50k steps, 3 seeds, 8,000 samples. **Seed 0 is the pilot's run**: `repa_coarse_s0` links to its
50k checkpoint and `labels.json`; only seeds 1 and 2 are trained. Submitted 30 Dec 2026: 565004, 565005 (train, seeds 1 and 2, a100), 565006 (sample and score).

Then the oracle rung, and the cluster rungs if the oracle's E1 rises above DiT's (.81).

### Official generators on CIFAR-100 (prepared 30 Dec 2026)

DiT, REPA and RCG as published, unmodified. The 32 px images are upsampled to 256 px with bicubic interpolation (`source_size: 32`; DiT and RCG do it in their own transforms, for REPA
`write_repa_data` does), and samples are downsampled to the scored 32 px. Labels: the 20 superclasses. All three keep their published samplers: DiT ancestral, 250 steps, guidance 1.5 (its
`sample_ddp.py`; the Cars DiT rungs used DDIM 25); REPA and RCG as on Cars. Conflicting images are excluded (`data/cifar100/splits/exclude.txt`).

**Step 0, reconstruction check, before any training.** Real val images go 32 -> 256 -> SD-VAE -> 256 -> 32 and are scored against val. Fixed before the run: go on if the fine evaluator's accuracy (E1) is at least
.70, i.e. within about .02 of the UNet ladder's 64 px route (.7225; KID .0130; real val .8917). Otherwise the route loses subclass detail that the UNet keeps, and we stop and report.

**Step 1, pilots** (seed 0, val, checkpoints every 25k steps to 150k): G-0c rule 2 for the budget; the RDM by `scripts/select_rdm.py`. The real copy rate is high on CIFAR-100 (about .71), so the copy limit
binds less than on Cars. **Step 2**: coarse rungs on test, 3 seeds, at the budgets of step 1; the pilot is seed 0, so only seeds 1 and 2 are trained. Then the oracle rungs.
The step 0 job fails below .70, so the pilots, which wait for its success, do not start.

| Step | Command | Node |
|---|---|---|
| 0 | `CONFIG=configs/recon_256_cifar100.yaml sbatch slurm/reconstruct_val.sh` | GPU |
| 1, DiT | `CONFIG=configs/gen_dit_pilot_cifar100.yaml sbatch slurm/train_dit.sh`, then `CONFIG=... sbatch --dependency=afterok:<job> slurm/sample_dit.sh` | 4 GPUs, then 1 |
| 1, REPA | `CONFIG=configs/gen_repa_pilot_cifar100.yaml sbatch slurm/train_repa.sh`, then `slurm/sample_repa.sh` in the same way | 4 GPUs, then 1 |
| 1, RCG | `CONFIG=configs/gen_rcg_pilot_cifar100.yaml sbatch slurm/train_rcg.sh` (resubmit after a time-out: it resumes), then `slurm/sample_rcg.sh` in the same way | 4 GPUs, then 1 |

Submitted 30 Dec 2026: 565007 (step 0); then DiT 565008 (train), 565009 (score); REPA 565010, 565011; RCG 565012, 565013 (a100; the second resumes after a time-out), 565014.

### Encoder comparison on DiT (Cars `maskcon_new`, test, seeds 0-2)
Does a better (or different) encoder give better subclass generation? Only the cluster file changes; true K_c on every rung, so K is held
fixed and only the encoder's partition varies. Rungs, with label ACC (train, seeds 0-2) and R2 ACC oracle K (test) of the encoder:

| rung | cluster file | encoder | label ACC | R2 ACC oracle K | status |
|---|---|---|---|---|---|
| `cluster_simclr` | `ksub_frozen_bodytype_new_simclr` (`configs/ksub_maskcon_new_simclr_frozen.yaml`) | SimCLR fine-tune of DINOv3-B (no labels) | .500 | 0.480 | done |
| `cluster_dinov3_base` | `ksub_frozen_bodytype_new_base` | frozen DINOv3-B | .724 | 0.727 | done |
| `cluster_dinov3_large` | `ksub_frozen_bodytype_new_large` | frozen DINOv3-L | .794 | 0.800 | done |
| `cluster_ksub` | `ksub_tau0025_bodytype_new_large_refresh` | final Cars ksub (DINOv3-L, own assignment) | .814 | 0.819 | done |
| oracle / coarse | fine classes / none | | 1 / - | | done |

All encoders are DINOv3-derived (CLIP-L is an evaluator; the fine-tuned baselines are DINOv3-B). `cluster_dinov3_base` (true K, label ACC .724)
also matches the label ACC of the done DINOv3-L K-hat rung (.720) with a different K: whether label ACC alone predicts generation.
**Analysis, fixed before any result.** Primary metrics CAS subclass and G3 TV; G6 purity secondary. (1) Dose-response: over the five cluster rungs
(including K-hat) and the oracle, Spearman rank correlation of label ACC with each primary metric, and a least-squares line (coarse is reported,
not fitted). (2) "A better encoder helps" only if `cluster_ksub` beats
`cluster_dinov3_large` on a primary metric by more than twice the larger seed std of the two rungs; otherwise "no detectable difference at 3
seeds". From the done rungs (CAS .618 / .662 / .747 at label ACC .720 / .794 / 1) the expected ksub gain is about +0.01 CAS, near the seed std
(0.012): the likely outcome of (2) is "no detectable difference", which is itself the answer for encoder gains of this size.
```
CONFIG=configs/ksub_maskcon_new_simclr_frozen.yaml sbatch slurm/train_ksub.sh                       # SimCLR cluster files (minutes)
for r in simclr dinov3_base ksub; do                                                                 # simclr after the job above
  for s in 0 1 2; do CONFIG=configs/gen_dit_cluster_${r}_maskcon_new.yaml SEED=$s sbatch --parsable slurm/train_dit.sh; done
done
CONFIG=configs/gen_dit_cluster_<r>_maskcon_new.yaml sbatch --dependency=afterok:<its three jobs> slurm/sample_dit.sh   # per rung
```
Cost: 9 train jobs of ~9 h on 4 GPUs, 3 sampling jobs.

Results (5 Dec 2026; test, seeds 0-2; training, sampling and scores git `be67263`-dirty; `reports/generation_maskcon_new/dit_cluster_{simclr,dinov3_base,ksub}.md`,
the DINOv3-L rungs from above). Conflicting images excluded (98 / 12 / 101). Mean ± seed std; G3 TV lower is better.

| rung | label ACC (train) | CAS subclass | G3 TV | G6 purity | G6 unmatched real | G1 FID | G1 recall | G2 coarse acc | G7 copies |
|---|---|---|---|---|---|---|---|---|---|
| DiT coarse | | .067 | .253 | | | **11.1** | **.450** | .803 | .038 |
| `cluster_simclr` | .500 | .485 ± .002 | .128 ± .003 | .632 ± .004 | 0 | 11.4 | .400 | .864 | .116 |
| `cluster_dinov3_large_khat` | .720 | .618 ± .027 | .096 ± .012 | .775 ± .032 | 2.4 | 11.7 | .418 | .852 | .109 |
| `cluster_dinov3_base` | .724 | .617 ± .002 | .096 ± .004 | .769 ± .014 | 0 | 11.8 | .411 | .852 | .111 |
| `cluster_dinov3_large` | .794 | .662 ± .012 | .084 ± .002 | .805 ± .005 | 0.04 | 11.9 | .411 | .851 | .110 |
| `cluster_ksub` | .814 | .666 ± .012 | .079 ± .002 | .808 ± .012 | 0 | 11.9 | .414 | .840 | .100 |
| DiT oracle | 1 | **.747** | **.056** | **.886** | 0 | 11.9 | .414 | .847 | .115 |

- **(1) Dose-response: generation follows label quality.** Over the five cluster rungs and the oracle, Spearman rho of label ACC with CAS subclass
  0.94, with G3 TV -0.94 (G6 purity 0.94); the one swap is between the two rungs at label ACC .720 / .724. Least-squares: CAS subclass = 0.231 +
  0.529 x label ACC, G3 TV = 0.201 - 0.147 x label ACC. DINOv3-B (true K) and DINOv3-L K-hat have the same label ACC with different K and
  generate alike (CAS .617 vs .618, TV .096 vs .096): label ACC, not the encoder or K as such, predicts generation.
- **(2) ksub vs frozen DINOv3-L (the fixed rule: difference > 2 x the larger seed std).** CAS subclass +0.004 (bar 0.024): no detectable difference.
  G3 TV -0.0047 (bar 0.0043): passes, by a margin of 0.0004, i.e. borderline. G6 purity +0.004 (std 0.012). Reading: the ksub encoder's +0.02
  label ACC moves generation by about what the dose-response line predicts (+0.01 CAS, -0.003 TV), which is at the edge of what 3 seeds resolve.
- A weak encoder costs a lot: SimCLR's labels (.500) lose 0.18 CAS and 0.044 TV against DINOv3-L, and SimCLR still beats coarse by far
  (CAS .485 vs .067).
- FID and recall do not see conditioning quality (11.4-11.9 over all cluster rungs; SimCLR has the best FID of them). Copying stays below the
  real rate (0.130) on every rung.

### Guidance sweep on DiT (Cars `maskcon_new`, val, seeds 0-2)

Every rung so far samples at one classifier-free guidance scale, w = 1.5, fixed before the pilots and never tuned (label dropout 0.1 in
training on both generators). Guidance could change how much the conditioning label's quality shows: a higher w pulls samples towards
their label (subclass fidelity: CAS, G3, G6, E1) at the cost of diversity (G1 recall, G5). The sweep re-samples the trained 75k checkpoints
of five DiT rungs (coarse, SimCLR, DINOv3-L and ksub clusters at true K, oracle; label ACC .50 to 1) at w in {1, 1.5, 2, 3, 4}, with the
same seeds, labels and initial noise per seed, so sets differ only in w. w = 1 is the conditional model without guidance (DiT's
`forward_with_cfg`: uncond + w (cond - uncond), on the first 3 latent channels as published). No training; choosing w is tuning, so every
set is scored against val (`configs/gen_dit_guidance_<rung>_maskcon_new.yaml`: the rung configs with only `sampling` changed).

Questions, fixed before any result:
1. Does guidance matter at all: w = 1 vs 1.5 per rung (difference > 2 x the larger seed std).
2. Does guidance widen or narrow the label-quality gap: the slope of CAS subclass (and G3 TV) on label ACC over the four cluster rungs and the
   oracle, per w.
3. The fidelity-diversity trade-off: CAS subclass, G3 TV, E1 against G1 recall, G5 excess KID and G7 copies (real val rate 0.134), per w.

Choice rule, if a w is taken to test: w* = the w with the highest mean CAS subclass on `cluster_dinov3_large` (the reference cluster rung)
whose G1 FID is within 10% of its FID at w = 1.5; ties go to the smaller w. The test rungs are re-sampled at w* only if w* != 1.5.

| step | command | node |
|---|---|---|
| sample, score (val), summarise; one job per rung (~15 sets, ~4.5 h) | `for r in coarse cluster_simclr cluster_dinov3_large cluster_ksub oracle; do CONFIG=configs/gen_dit_guidance_${r}_maskcon_new.yaml sbatch slurm/guidance_dit.sh; done` | GPU |

Output: `<derived_root>/generation_maskcon_new/dit_<rung>_s<seed>/step075000_ddim25_w<w>/`, scores in
`reports/generation_maskcon_new/dit_<rung>_s<seed>_step075000_ddim25_w<w>_A/`, summary `reports/generation_maskcon_new/dit_guidance.{csv,md,png}`
(`scripts/summarize_guidance.py`; the last job to finish summarises all rungs). `scripts/summarize_generation.py` ignores the sweep sets.

Results (7 Dec 2026; jobs 493772-493776; val, seeds 0-2; sampling and scores git `0fa2ada`-dirty; `reports/generation_maskcon_new/dit_guidance.md`).
Conflicting images excluded (98 / 12 / 101). Mean over seeds; FID on val is higher than on test (fewer real images).

| rung (label ACC) | w | CAS subclass | G3 TV | G6 purity | G1 FID | G1 recall | G5 excess KID | G7 copies |
|---|---|---|---|---|---|---|---|---|
| coarse | 1 / 1.5 / 2 / 4 | .070 / .072 / .074 / .069 | .252 / .258 / .287 / .361 | | 27.9 / 27.4 / 27.4 / 28.8 | .568 / .556 / .538 / .511 | 1.58 / 1.49 / 1.50 / 1.60 | .036 / .038 / .040 / .046 |
| `cluster_simclr` (.500) | 1 / 1.5 / 2 / 4 | .533 / .536 / .537 / .514 | .157 / .141 / .136 / .148 | .585 / .632 / .649 / .675 | 28.7 / 27.9 / 27.8 / 30.0 | .495 / .527 / .544 / .561 | 1.17 / 1.06 / 1.06 / 1.29 | .061 / .116 / .159 / .235 |
| `cluster_dinov3_large` (.794) | 1 / 1.5 / 2 / 4 | **.683** / .675 / .669 / .629 | .115 / .099 / .097 / .098 | .746 / .805 / .827 / .848 | 28.9 / 28.2 / 28.1 / 31.1 | .506 / .516 / .536 / .563 | 1.12 / 1.02 / 1.05 / 1.31 | .061 / .110 / .148 / .225 |
| `cluster_ksub` (.814) | 1 / 1.5 / 2 / 4 | .685 / .692 / .681 / .633 | .113 / .091 / .091 / .096 | .751 / .808 / .831 / .853 | 29.3 / 28.3 / 27.9 / 30.2 | .498 / .522 / .533 / .572 | 1.15 / 1.04 / 1.07 / 1.30 | .054 / .100 / .139 / .215 |
| oracle (1) | 1 / 1.5 / 2 / 4 | .732 / .750 / .749 / .696 | .096 / .071 / .063 / .058 | .813 / .886 / .912 / .933 | 29.2 / 28.3 / 28.2 / 30.8 | .492 / .509 / .532 / .565 | 1.12 / 1.05 / 1.08 / 1.33 | .065 / .115 / .155 / .233 |

w = 3 is in the report.
- **(1) Guidance matters, but not for CAS.** w = 1 vs 1.5 (bar: 2 x the larger seed std): CAS subclass differs on no rung (|diff| <= 0.019,
  under the bar everywhere). On every cluster rung and the oracle, w = 1.5 gives better G3 TV (by 0.016-0.025) and G6 purity (by 0.05-0.07) and lower G5 excess KID.
  The copy rate also doubles (0.05-0.06 to 0.10-0.12), still below the real val rate 0.134. Above w = 2, CAS falls on every rung and
  copies reach 0.22-0.24, above the real rate.
- **(2) Guidance neither widens nor narrows the label-quality gap.** Only three cluster rungs were swept (SimCLR, DINOv3-L, ksub; label ACC .500 / .794
  / .814, train), plus the oracle. The least-squares slope of CAS subclass on label ACC is 0.41 / 0.44 / 0.43 / 0.39 / 0.37 at w = 1 / 1.5 / 2 / 3 / 4,
  and the G3 TV slope is -0.13 / -0.14 / -0.15 / -0.17 / -0.18. At high w TV leans a little more on label quality and CAS a little less. Either way the
  rung order and the gaps hold at every w.
- **(3) Trade-off.** Raising w buys G3 TV, G6 purity and E1 (oracle 0.71 to 0.89) at the cost of copies and, beyond w = 2, FID and KID.
  G1 recall *rises* with w on the conditioned rungs, so recall does not measure the diversity lost here.
- **Choice rule:** on `cluster_dinov3_large` CAS subclass is highest at w = 1 (0.683; FID 28.9, within 10% of 28.2 at w = 1.5), so **w* = 1**.
  By the rule the test rungs are re-sampled at w = 1. Caveat, stated with the result and not acted on: the margin over w = 1.5 (0.007) is
  below the bar of (1), and at w = 1 G3 TV and G6 purity are clearly worse. w = 1 is the choice by CAS alone, not a better operating point.
