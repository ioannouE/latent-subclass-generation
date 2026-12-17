# Second encoder: does CLIP-L hold subclass information that DINOv3-L lacks? (spec, 17 Dec 2026, written before any run)

**Why.** On frozen DINOv3-L every label-free method stops near the same number (Cars `maskcon_new`, ACC oracle K: k-means 0.800, diffusion maps
0.812, fine-tuned FALCON 0.804, ksub 0.820), while the fine labels are linearly readable (fine probe 0.950) and the true subclass means give
0.915 on val (docs/EXPERIMENT_SOFT.md, M2). Soft clustering, graph clustering and chaining all re-read the same DINO similarities. A second
encoder trained differently (CLIP-L: image-text) is new information. This is a gate on frozen features: no method, no training.

**Question.** Does adding frozen CLIP-L to frozen DINOv3-L recover subclasses better than DINOv3-L alone, with K known?

## Method (`scripts/encoder_gate.py`, `configs/encoder_gate.yaml`)
Cached features, both L2-normalised, all five benchmarks: Cars `maskcon_new` and `make` (256 px), CIFAR-100 (32 px), Living-17 and Entity-30
(224 px). Per coarse class with K_c >= 2 and seed 0-2; K_c given; fitted on train, scored on val; test is not used. Conflicting images are
excluded on every benchmark (`load_split`; counts in each summary).

Three spaces: `dinov3_large` (reference), `clip_l`, and `concat` = both side by side, each divided by the RMS distance of the class's train images
to their mean (`equal_spread`), so that each encoder contributes the same spread. Without this DINOv3-L would dominate: its within-class
distances are 1.4 to 2 times CLIP-L's (reports/features.md). The scaling uses coarse labels only and is fixed, not tuned.

| arm | what it is |
|---|---|
| `acc_<space>` | k-means (10 inits) on train, val images to the nearest centre by cosine: ksub's frozen readout, scored as ACC own |
| `true_<space>` | **diagnostic, uses fine labels, never a method:** val images to the nearest true train subclass mean (plain accuracy) |
| `group_<space>` | **diagnostic, uses fine labels:** only the subclasses that DINOv3-L's k-means merges on train (two or more subclasses whose largest share is in the same cluster, `merged_groups`); their val images go to the nearest true mean among the subclasses of their group |

Also reported, descriptive: the share of DINOv3-L's wrong val images (`acc`) that CLIP-L's own clusters get right, next to CLIP-L's overall ACC.

**Statistics.** Paired bootstrap over val images (1,000 resamples within coarse class, seeds averaged, macro over classes; 95% CI). The
cluster-to-subclass matching is fixed once on all val images (`matched_correct`), so resamples are not re-matched: that avoids the artefact noted in
docs/EXPERIMENT_SOFT.md, M2.

**Code check.** `acc_dinov3_large` on Cars `maskcon_new` must reproduce M2's `kmeans` arm (0.818 ± 0.002): same k-means, seeds and readout.

## Rules, fixed now
Per benchmark, each rule passes if the 95% CI of `concat` minus `dinov3_large` is above 0:
1. **clusters** (primary): `acc`. A label-free clustering gains from the second encoder.
2. **information**: `true`. The joint space separates the subclasses better, whether or not k-means finds it.
3. **pairs** (explains, decides nothing): `group`. CLIP-L helps exactly where DINOv3-L merges subclasses.

Across benchmarks, Cars counts once (`maskcon_new` decides, `make` is reported: same images), so there are four:
- **Go** if *clusters* passes on at least two of the four and `concat` is not below the reference (CI entirely below 0) on any. Next: a spec
  for a method that uses both encoders.
- **Information only** if that fails but *information* passes on at least two of the four: the information is there and k-means on the joint
  space does not use it. Next: a spec for an objective that looks for a labelling learnable in both spaces (e.g. TURTLE, Gadetsky et al. 2024).
- **Stop** otherwise: CLIP-L adds nothing to DINOv3-L for subclass recovery, and the second-encoder route is closed for this encoder.

Three rules on five benchmarks are 15 intervals; the two-benchmark requirement is the guard. No weight, PCA or K is tuned after seeing results.

## Limits, known in advance
- **Circularity.** CLIP-L is the encoder of the generation metrics G4-G6, CAS, B2 and B4 (docs/METRICS.md). This gate is on the representation side
  only. A generator conditioned on clusters built with CLIP-L would break the evaluator rule (docs/PLAN.md, A3), so a follow-up spec must use
  another second encoder or drop those metrics for such rows.
- Known K only. Unknown K is a separate problem (docs/EXPERIMENT_KSUB.md) and is not tested here.
- One second encoder, one way of joining (concatenation). A pass or a fail says nothing about other encoders or about agreement objectives.
- Cars val is small (803 images, about 4 per subclass): the Cars intervals will be wide, most of all for `group`.
- CLIP-L alone is well below DINOv3-L on Cars (test ACC oracle K 0.674 vs 0.800), so a fail on Cars is the expected outcome there; no
  expectation is stated for CIFAR-100 and BREEDS.

## Commands
```
python -m pytest -q tests/test_clustering.py tests/test_no_fine_labels.py
sbatch slurm/encoder_gate.sh        # CPU, all five benchmarks in turn; Entity-30 sets the memory (128G)
```
Output: `reports/encoder_gate_{maskcon_new,make}_val/`, `reports/{cifar100,breeds_living17,breeds_entity30}/encoder_gate_val/`
(`summary.md`, `bootstrap.csv`).

## Result (18 Dec 2026; job 519648, CPU, 6.5 min; val, seeds 0-2; git `eccce78`-dirty): stop
`reports/encoder_gate_{maskcon_new,make}_val/`, `reports/{cifar100,breeds_living17,breeds_entity30}/encoder_gate_val/` (`summary.md`, `bootstrap.csv`).
Macro over coarse classes, seeds averaged; differences are `concat` minus DINOv3-L with the 95% CI. Conflicting images excluded on every benchmark
(counts in each summary). Uses K.

| benchmark | `acc` DINOv3-L / CLIP-L / concat | clusters: `acc` difference | `true` DINOv3-L / concat | information: `true` difference | pairs: `group` difference |
|---|---|---|---|---|---|
| Cars `maskcon_new` | 0.818 / 0.698 / 0.822 | +0.005 [-0.011, 0.021] | 0.910 / 0.918 | +0.008 [-0.009, 0.028] | +0.008 [-0.051, 0.072] |
| Cars `make` | 0.801 / 0.730 / 0.801 | 0.000 [-0.018, 0.019] | 0.919 / 0.926 | +0.007 [-0.007, 0.021] | +0.012 [-0.013, 0.038] |
| CIFAR-100 | 0.907 / 0.548 / 0.871 | **-0.035 [-0.044, -0.027]** | 0.943 / 0.939 | -0.005 [-0.010, 0.000] | -0.010 [-0.046, 0.027] |
| Living-17 | 0.870 / 0.802 / 0.890 | **+0.020 [0.016, 0.024]** | 0.914 / 0.915 | +0.001 [-0.002, 0.004] | +0.010 [-0.003, 0.024] |
| Entity-30 | 0.906 / 0.778 / 0.898 | **-0.008 [-0.010, -0.005]** | 0.942 / 0.943 | +0.001 [0.000, 0.003] | +0.004 [-0.006, 0.015] |

- **Verdict by the fixed rules: stop.** *Clusters* passes on one of the four benchmarks (Living-17) and `concat` is below DINOv3-L on two
  (CIFAR-100, Entity-30). *Information* passes on none, so the "information only" branch does not apply either. *Pairs* passes on none.
- **CLIP-L holds no subclass information that DINOv3-L lacks.** With the true subclass means, adding CLIP-L changes accuracy by -0.005 to +0.008,
  and no interval lies above 0. CLIP-L alone is below DINOv3-L on every benchmark, for `acc` (by 0.07 to 0.36) and for `true` (0.02 to 0.11).
- **The errors are shared.** Of DINOv3-L's wrong val images, CLIP-L's own clusters get 31-55% right, against 55-80% of all images: the images
  DINOv3-L gets wrong are harder for CLIP-L too.
- **The Living-17 pass is one superclass.** Butterfly rises from 0.619 to 0.973 and accounts for the whole +0.020 (0.354 / 17); monkey falls
  (0.724 to 0.662). DINOv3-L's true means already separate the butterflies (0.967; 0.975 with CLIP-L added, and *information* does not move), so this is
  k-means finding a partition it missed, not new information.
- **Code check passes:** `acc` of DINOv3-L on Cars `maskcon_new` is 0.818, as M2's `kmeans` (0.818 ± 0.002).
- **By-product, on DINOv3-L alone with known K:** k-means is 0.036-0.044 below the true-means accuracy on CIFAR-100, Living-17 and Entity-30
  (0.907 / 0.943, 0.870 / 0.914, 0.906 / 0.942), and 0.09-0.12 below it on Cars (0.818 / 0.910, 0.801 / 0.919). With K known there is little left
  for a better clustering on CIFAR-100 and BREEDS; on Cars there is.
- Limits as stated: one second encoder and one way of joining. On CIFAR-100 CLIP-L reads 32 px images and is weak (0.548), which is why joining hurts there.
