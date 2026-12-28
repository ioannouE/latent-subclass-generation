# What improved latent subclass discovery?

**Validation research sprint, 21–22 December 2026. Stanford Cars `maskcon_new` and CIFAR-100.**

## Decision

**Keep the persistent-branch count estimator and the retrieval result. Treat the representation as a research candidate.** At identical training-derived counts, the joint embedding improved retrieval over simple DINO–ksub concatenation in every coarse class on both datasets. It also improved coarse separation and retained the underlying vectors. Assignment accuracy did not consistently beat concatenation. Most of the CIFAR-100 improvement over the original pipeline comes from estimating the count.

These are exploratory results. I used validation outcomes to develop the methods and chose which contrasts to highlight after seeing them. There is no independent test-set confirmation or state-of-the-art claim.

## What changed

I reviewed the [21 December update](../latex/updates/2026-12-21.tex), [ksub history](../docs/EXPERIMENT_KSUB.md), [soft clustering](../docs/EXPERIMENT_SOFT.md), [CSPEC](../docs/EXPERIMENT_CSPEC.md), [metrics](../docs/METRICS.md) and the existing per-class and count reports. Three observations shaped the experiments.

1. Strong coarse supervision can remove fine variation. The existing unknown-count a2f method uses extra prototypes during training and fewer at assignment. Its frozen features are valuable even when a final centroid assignment is wrong.
2. On Cars, similar models sometimes share a centroid while a different model consumes two. I tested paired split and merge moves under a soft mass penalty.
3. On CIFAR-100, pooled silhouette returns six groups for every superclass. I replaced one vote per class with many votes for the sizes of persistent branches in random-subspace Ward trees. The resulting estimator selected five in each superclass without reading a true count.

The [method and related work](METHOD.md) describe the formulas and the closest prior art. The **joint** representation keeps normalized DINO and existing coarse-only ksub features, adds a coarse prediction, and predicts two sets of pseudo-labels from the training set. One comes from tree cuts near the inferred mass. The other comes from repaired centroid assignments. The predictors use closed-form ridge regression. Query images require no label for embedding.

## Protocol

- Train and validation only. The official exclusions removed conflicting images in all runs. Cars excludes 211 across the repository splits, leaving 7,231 training and 803 validation images. CIFAR-100 excludes 90, leaving 44,932 and 4,995. Backbone inputs are the repository's DINOv3-L bbox15 256 and native 32 caches respectively.
- Fitting sees training coarse labels only. The paired comparisons use the same inferred count per coarse class and seed. The ksub input is the cached unknown-count pooled a2f head, still trained at its original estimated scale. For pooled controls only, the runner reads the estimator, seed, coarse ID and estimated count columns of the original reports.
- The primary readout fits k-means on all dimensions of the training vectors, ten starts, and assigns validation examples to normalized centroids within the provided coarse class. **This is ACC own**, with a one-to-one Hungarian match on validation. It differs from benchmark R2 clustering directly on evaluation PCA features. Unmatched assignments are errors.
- Results average equally over coarse classes and then over seeds 0–2. The seed spread includes count changes. MaskCon uses the available seed-0 head with three readout seeds. The fine probe is a separate evaluation-only fit using train fine labels. It does not feed back into training.
- **Coverage** is the fraction of fine classes with at least half their validation images correctly matched, calculated within coarse class and seed before averaging. A separate failure count applies the threshold after averaging each fine class across seeds, matching the December update. Coverage here measures discovery. It says nothing about synthetic-image diversity.

## Count estimation and assignment

| Frozen input or representation | Count rule | Cars ACC | CIFAR ACC | Cars coverage | CIFAR coverage |
|---|---|---:|---:|---:|---:|
| DINO | Original pooled silhouette | 80.73 | 82.78 | 85.38 | 96.00 |
| ksub a2f | Original pooled silhouette | 82.85 | 84.77 | 88.74 | 97.33 |
| LeJEPA-L | Original pooled silhouette | 79.43 | 82.69 | 85.72 | 95.00 |
| MaskCon | Original pooled silhouette | 73.16 | 81.95 | 83.28 | 94.67 |
| DINO | Ward votes | 81.39 | 90.70 | 86.22 | 96.00 |
| ksub a2f | Ward votes | 83.62 | 91.54 | 90.10 | 97.67 |
| DINO + ksub | Ward votes | 83.63 | 91.86 | 88.68 | 97.67 |
| Tree predictions on DINO | Ward votes | 81.86 | 90.88 | 86.42 | 96.00 |
| Tree predictions + ksub | Ward votes | 83.54 | **92.53** | 88.57 | **98.00** |
| Repaired predictions on DINO + ksub | Ward votes | **85.19** | 91.72 | 90.15 | 97.67 |
| Joint predictions | Ward votes | 84.88 | 91.90 | **90.19** | 97.67 |

All entries are percentages. Bold marks the best displayed value per column. All rows use the ordinary readout. Seed-wise and further controls are in the linked tables below.

![Validation results under ordinary k-means](results/summary/validation.png)

Mean absolute count error fell from **0.75 to 0.42** on Cars and **1.00 to 0.00** on CIFAR-100. With DINO held fixed, the count change alone added 0.66 and 7.92 percentage points of accuracy. With Ward counts fixed, the joint representation added another 3.49 and 1.21 points over DINO. Against concatenation, its gains were 1.25 and 0.04 points.

The split-and-merge readout raises Cars ACC to 84.46 for DINO, 86.00 for ksub, 86.80 for concatenation, 86.94 for repaired predictions and 86.69 for joint predictions. A coarse-only neighbor vote on concatenation also reached about 87%. Thus the better readout largely removes the joint embedding's Cars assignment advantage over simple fusion. With matched DINO counts, the repository diffusion implementation on train PCA-50, followed by centroid transfer, reached 85.0 on Cars and 79.9 on CIFAR-100.

## Representation quality

For each validation image, rank **all training images of its coarse class** by cosine similarity. Average precision rewards retrieving the whole fine class early in that ranking. Macro mAP averages queries within coarse class, then classes and seeds. This metric was added during the sprint. It is independent of centroid fitting and Hungarian matching. The validation Recall@1 column instead uses the nearest *other validation image* in the coarse class, following R2.

| Dataset | Embedding | mAP ↑ | Recall@1 ↑ | Coarse kNN ↑ | d0/d1 ↓ | d1/d2 ↓ | Variance ratio | Subclass PR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Cars | DINO | 80.01 | 84.59 | 95.38 | .409 | .880 | .421 | 2.50 |
| Cars | ksub | 82.41 | 84.65 | 96.43 | .449 | .934 | .459 | 2.61 |
| Cars | Concatenation | 84.04 | 86.05 | 96.28 | .431 | .908 | .443 | 2.58 |
| Cars | Joint | **84.99** | **86.20** | **96.55** | **.383** | **.799** | .395 | 2.52 |
| CIFAR | DINO | 76.53 | 92.04 | 96.42 | .734 | .921 | .773 | 21.79 |
| CIFAR | ksub | 85.20 | 92.85 | 96.28 | .687 | 1.016 | .732 | 24.15 |
| CIFAR | Concatenation | 86.20 | 93.58 | 96.74 | .708 | .970 | .751 | 24.71 |
| CIFAR | Joint | **87.90** | **93.83** | **97.10** | **.610** | **.831** | .659 | 22.65 |

The distance ratios compare same-subclass versus different-subclass pairs within a coarse class, and different-subclass versus different-coarse pairs. Both improved on the two datasets. The joint representation retains a recoverable copy of the input and similar or higher subclass participation ratio (PR) than frozen DINO. **Variation did contract**, especially on CIFAR-100, and PR fell relative to concatenation. Cars PR is limited by the few examples per subclass. Assignment stability across seeds, measured by ARI, also fell versus DINO (.895 to .877 on Cars, .994 to .911 on CIFAR).

The within-coarse fine probe went from 95.09 to 94.19 on Cars and 96.25 to 96.19 on CIFAR. The evidence supports a change to the metric used for ranking. It does not demonstrate more linearly accessible information. Even top-1 training-gallery retrieval changed little on Cars (92.36 to 92.56).

![Paired class effects](results/summary/paired.png)

## How reliable are the gains?

The intervals below resample coarse classes with replacement 10,000 times after averaging over seeds. They measure sensitivity to which coarse classes are represented. They do not account for method selection or shared training data. Eight Cars classes are a particularly small sample.

| Joint minus control, percentage points | Cars mean [95% interval] | CIFAR mean [95% interval] |
|---|---:|---:|
| ACC vs DINO at matched counts | +3.49 [2.38, 4.79] | +1.21 [−0.29, 2.86] |
| ACC vs concatenation | +1.25 [−0.19, 2.67] | +0.04 [−0.05, 0.15] |
| mAP vs DINO | +4.98 [3.49, 6.31] | +11.37 [9.25, 13.48] |
| mAP vs concatenation | +0.95 [0.65, 1.33] | +1.70 [1.44, 1.98] |

The joint model beats concatenation on mAP in 8/8 and 20/20 coarse classes in each of the three seeds. It wins ACC in 5/8 and 7/20. On Cars, recomputing the Hungarian match without the scored image and requiring another supporting example reduces DINO, concatenation and joint ACC to 73.08, 76.52 and 79.08. Their ordering survives. The failure count goes from 29 for DINO to 19 for joint, but ksub alone has just 15. Class-macro coverage and total failure counts weight different events.

### Which subclasses benefited?

Slurm audit 530472 reconstructed ACC and mAP from individual query records and verified every reported failure count for DINO, ksub, concatenation and joint under ordinary matched-count k-means. Relative to concatenation, joint improved mean AP for **161/196 Cars models and 95/100 CIFAR classes**. The tenth percentile across subclasses barely changed on Cars (56.70 to 56.65) and improved on CIFAR (67.72 to 69.54). Relative to DINO, joint recovered 13 previously missed Cars models but lost three. Relative to ksub alone it recovered three and lost seven. On CIFAR it recovered four and lost two relative to DINO, with no threshold crossings relative to ksub. See [Cars subclass data](results/summary/maskcon_new/by_subclass.csv) and [CIFAR subclass data](results/summary/cifar100/by_subclass.csv).

Two examples explain why retrieval and one-to-one assignment need separate scores.

- **CIFAR aquatic mammals.** Under matched counts, the seed-averaged matched fraction for otter rises from 40.8% with DINO to 89.8% with joint, while dolphin falls from 100% to 42%. The joint model still retrieves dolphins with 77.8% AP. An apparently correct count does not guarantee that each label gets its own group.
- **Cars Cab.** The count is correct in all three seeds. The Chevrolet Silverado 1500 Hybrid Crew Cab 2012 reaches 91.7% matched recovery but only 35.7% AP. The Silverado 2500HD Regular Cab 2012 reaches 25% recovery and 20.7% AP. The tiny validation support per model makes these diagnostic examples, not population estimates.

## What the controls ruled out

**Distillation ablation.** On DINO + ksub under ordinary k-means, predicting plain k-means targets gives 84.31 / 91.72 ACC (Cars / CIFAR). Adding split and merge search without a size penalty gives 84.55 / 91.80. Adding the penalty gives 85.19 / 91.72. Predicting only the repaired fine block gives 85.29 / 91.70, with much weaker coarse separation (.919 / .963 for d1/d2). The coarse block supports the desired ordering. It contributes little to identifying individual models. Neither the two-target model nor the repaired model leads every metric.

**Simpler alternatives.** The contextual fine-only neighbor vote with split-and-merge reaches 86.02 / 92.64 ACC, 90.73 / 98.67 coverage and 84.81 / 88.12 mAP. That is a serious alternative on CIFAR, but its d1/d2 is .929 / .965. The coarse-only neighbor vote reaches 86.99 / 91.82 ACC. Adding mirrored features gave little consistent benefit. Local-difference whitening and ordinary within-class whitening did not justify further tuning. Simple smoothing improved retrieval while reducing effective dimension.

**Training resamples.** Ten draws retaining 80% of each training coarse class, with no cached ksub head, compared the tree-only representation to DINO at matched counts. With k-means, mean ACC moved from 81.55 to 82.49 on Cars and 90.55 to 91.11 on CIFAR. mAP rose from 80.13 to 82.38 and 76.53 to 84.50. With split-and-merge, Cars ACC moved from 84.77 to 84.49 and CIFAR from 90.66 to 91.30. This checks the tree-only method. It does not validate the full joint head under retraining.

**Uneven sampling.** In ten stress draws retaining 40–100% by coarse class, the adaptive variant reduced mean count error from 6.90 to 3.60 on Cars and 1.385 to .600 on CIFAR. The repository's separate 30–100% control gives the following accuracy with frozen DINO. It uses exactly the earlier per-seed sampling rule.

| Count rule | Cars | CIFAR |
|---|---:|---:|
| Original pooled silhouette | 75.35 | 75.44 |
| Shared Ward mass | 71.72 | 71.79 |
| Adaptive Ward mass | 74.33 | 85.47 |

See the original [Cars](../reports/kest_pool_tail_maskcon_new_val/summary.csv) and [CIFAR](../reports/cifar100/kest_pool_tail_val/summary.csv) controls. On isotropic noise and independently column-shuffled features, single-tree estimates selected pairs. This prompted the explicit abstention guard in the six-tree estimator. The six-tree adaptive diagnostic abstained in every shuffled draw. It is not a calibrated test for the existence of subgroups.

## Publication assessment

The strongest result is that a scale learned from the distribution of persistent branch sizes can transfer to new images through prediction, yielding more useful within-class rankings. The strongest challenge is that several simpler variants match or exceed individual assignment results. The closest conceptual overlap is [BuCSFR](https://openaccess.thecvf.com/content/ICCV2025/papers/Shi_Learning_Separable_Fine-Grained_Representation_via_Dendrogram_Construction_from_Coarse_Labels_ICCV_2025_paper.pdf), which already learns fine representations from bottom-up hierarchies. The [method note](METHOD.md) separates earlier ideas from the proposed contribution.

Before an ICML claim, freeze one shared recipe and a primary endpoint, hold the encoder and counts fixed across methods, and compare with BuCSFR, simple concatenation, ksub, and the strongest neighbor vote. Use unseen hierarchies and natural long tails, then score the official test sets once. Include a control that permutes pseudo-labels within coarse class while preserving occupancy, to isolate semantic information from dimensional expansion. No generation experiment was performed.

## Evidence and execution

- [Cars summary](results/summary/maskcon_new/summary.csv) and [CIFAR summary](results/summary/cifar100/summary.csv)
- [Cars paired effects](results/summary/maskcon_new/paired.csv) and [CIFAR paired effects](results/summary/cifar100/paired.csv)
- [Cars per class](results/summary/maskcon_new/per_class.csv) and [CIFAR per class](results/summary/cifar100/per_class.csv)
- [Reproduction commands](README.md) and [method, proof and references](METHOD.md)

Slurm jobs were 530291 for the baselines, 530301 and 530304 for geometry and hierarchy controls, 530306 and 530310 for the pilot forest and search, 530312 and 530326 for perturbations, 530314 for matched readouts, 530317 for contextual predictions, 530318 for resampling, 530343 for distillation, 530359 for probes, 530386 for ablations, 530429 for imbalance, and 530434 for the joint model. Reporting and synthetic tests used 530449 and 530450. All seven synthetic tests passed.

Early runs 530288, 530296 and 530300 encountered an import conflict or native numerical crashes. I corrected the imports, isolated workers, limited numerical threads and reran the affected experiments. A YAML null token in 530308 was also corrected and the stress test repeated as 530312. Partial pilot results are excluded. The code and outputs live under `codex_sprint`, with no changes to the existing training pipeline.
