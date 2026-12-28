# Iteration 1 · Unknown-count discovery from coarse supervision

**Frozen record of the 21–22 December validation sprint at repository revision `cad520f`.** The sprint code was uncommitted. Keep the [checksums](ARTIFACTS.sha256), [configs](configs/) and result manifests with the repository. This document consolidates the protocol, results, method and commands as they stood before iteration 2.

## The two estimates of K

The key distinction is between the number of prototypes used to learn a head and the number of centroids used to evaluate a representation.

| Stage | Cars and CIFAR-100 |
|---|---|
| Input | L2-normalized frozen DINOv3-L CLS features |
| Existing ksub head | Unknown-count a2f, trained with twice the **pooled silhouette** estimate |
| Pooled baseline readout | Original pooled silhouette counts |
| Matched readouts | **Persistent Ward branch** counts inferred from frozen training DINO only, shared among representations within each seed |
| Concatenation | Unit-normalize each of DINO and a2f separately, concatenate with equal weights, normalize again |
| Joint model | Concatenation plus predicted coarse, cut and repaired-group membership blocks |

**No iteration 1 head was retrained at Ward counts.** On CIFAR, the a2f head used 12 prototypes per superclass during training and the matched evaluation used five centroids. The gain from changing the count is separable from the gain from changing the embedding.

## Reconstructing the input features

The reproduction commands later in this report assume the existing cluster caches. Use the repository diffusion environment with the installed editable package, the original hierarchy, split and exclusion files and the feature manifests. The DINO caches come from [Cars features](../configs/features.yaml) and [CIFAR features](../configs/features_cifar100.yaml). Match rows by image ID, preserving the order returned by `load_split`. For the mirror control, use the horizontal flip features produced by [train_geosub.py](../scripts/train_geosub.py). The matched experiment and the joint model require only clean DINO and pooled a2f vectors. The wider reference table additionally uses the repository's existing LeJEPA, MaskCon and patch caches. [data.yaml](configs/data.yaml) enumerates names and paths.

| Setting | Cars | CIFAR-100 |
|---|---|---|
| Original recipe | [maskcon_new](../configs/ksub_maskcon_new_pool.yaml) | [cifar100](../configs/ksub_cifar100_pool.yaml) |
| Crop | bbox15_256 | native_32 |
| Coarse classes × images per batch | 8 × 32 | 20 × 16 |
| Assignment temperature | 0.025 | 0.05 |
| K-means refresh interval | 1 epoch | No periodic reset |
| Cached name, replacing SEED by 0, 1 or 2 | ksub_a2f_bodytype_new_large_pool_sSEED_256 | ksub_a2f_large_pool_sSEED_32 |

The original trainer uses the pooled rule on train features. Project each coarse class to its own 50 PCs, select a silhouette count up to 60 with the repository's low-silhouette gap fallback, and take the median images per estimated group across classes. Divide each class size by this median, round and clamp below at one. Use the original implementation in [ksub/model.py](../lsgen/methods/repr/ksub/model.py) and [representation.py](../lsgen/eval/representation.py) for exact rounding, clustering and seed handling.

The residual head has hidden width 2048. It starts as the identity on unit inputs. The a2f loss weights are 0.1 coarse SupCon, 1 soft within-class contrastive and 1 variance floor. Both contrastive temperatures are 0.1. Initialize prototypes by ten-start k-means and update by EMA with momentum 0.99. Train for 100 epochs with AdamW, initial target LR 0.001, five warmup epochs, cosine decay and weight decay 0.05. See [training code](../scripts/train_ksub.py) and [full loss definitions](../docs/EXPERIMENT_KSUB.md). Reuse trained caches to reproduce this validation sprint. The upstream pooled configs also include their own test evaluation, which was outside the sprint.

## Reading the experiments

- `matched/concat` is the equal-weight baseline. `matched/combined` joins the **normalized tree representation** with 0.7 times normalized ksub. It differs from `joint/joint`.
- `distill/dual` predicts repaired groups from the two input encoders. `ablation/repaired` independently repeats that setting. The joint model uses a separate DINO predictor for the cut targets.
- `context` predicts targets from the nearest round(square root of inferred mass) training examples, with a minimum of two, cosine softmax temperature 0.07 and self-exclusion on train. It tests coarse-only, fine-only and combined votes.
- `resample` refits from DINO alone on each reduced training set. Reusing the full-sample ksub head here would have exposed held-out training examples.
- All results below are validation measurements. The paired tables are primary for attributing representation effects. Never compare a pooled row to a Ward row and attribute the full difference to the representation.

## What improved latent subclass discovery?

**Validation research sprint, 21–22 December 2026. Stanford Cars `maskcon_new` and CIFAR-100.**

### Decision

**Keep the persistent-branch count estimator and the retrieval result. Treat the representation as a research candidate.** At identical training-derived counts, the joint embedding improved retrieval over simple DINO–ksub concatenation in every coarse class on both datasets. It also improved coarse separation and retained the underlying vectors. Assignment accuracy did not consistently beat concatenation. Most of the CIFAR-100 improvement over the original pipeline comes from estimating the count.

These are exploratory results. I used validation outcomes to develop the methods and chose which contrasts to highlight after seeing them. There is no independent test-set confirmation or state-of-the-art claim.

### What changed

I reviewed the [21 December update](../latex/updates/2026-12-21.tex), [ksub history](../docs/EXPERIMENT_KSUB.md), [soft clustering](../docs/EXPERIMENT_SOFT.md), [CSPEC](../docs/EXPERIMENT_CSPEC.md), [metrics](../docs/METRICS.md) and the existing per-class and count reports. Three observations shaped the experiments.

1. Strong coarse supervision can remove fine variation. The existing unknown-count a2f method uses extra prototypes during training and fewer at assignment. Its frozen features are valuable even when a final centroid assignment is wrong.
2. On Cars, similar models sometimes share a centroid while a different model consumes two. I tested paired split and merge moves under a soft mass penalty.
3. On CIFAR-100, pooled silhouette returns six groups for every superclass. I replaced one vote per class with many votes for the sizes of persistent branches in random-subspace Ward trees. The resulting estimator selected five in each superclass without reading a true count.

The [method and related work](METHOD.md) describe the formulas and the closest prior art. The **joint** representation keeps normalized DINO and existing coarse-only ksub features, adds a coarse prediction, and predicts two sets of pseudo-labels from the training set. One comes from tree cuts near the inferred mass. The other comes from repaired centroid assignments. The predictors use closed-form ridge regression. Query images require no label for embedding.

### Protocol

- Train and validation only. The official exclusions removed conflicting images in all runs. Cars excludes 211 across the repository splits, leaving 7,231 training and 803 validation images. CIFAR-100 excludes 90, leaving 44,932 and 4,995. Backbone inputs are the repository's DINOv3-L bbox15 256 and native 32 caches respectively.
- Fitting sees training coarse labels only. The paired comparisons use the same inferred count per coarse class and seed. The ksub input is the cached unknown-count pooled a2f head, still trained at its original estimated scale. For pooled controls only, the runner reads the estimator, seed, coarse ID and estimated count columns of the original reports.
- The primary readout fits k-means on all dimensions of the training vectors, ten starts, and assigns validation examples to normalized centroids within the provided coarse class. **This is ACC own**, with a one-to-one Hungarian match on validation. It differs from benchmark R2 clustering directly on evaluation PCA features. Unmatched assignments are errors.
- Results average equally over coarse classes and then over seeds 0–2. The seed spread includes count changes. MaskCon uses the available seed-0 head with three readout seeds. The fine probe is a separate evaluation-only fit using train fine labels. It does not feed back into training.
- **Coverage** is the fraction of fine classes with at least half their validation images correctly matched, calculated within coarse class and seed before averaging. A separate failure count applies the threshold after averaging each fine class across seeds, matching the December update. Coverage here measures discovery. It says nothing about synthetic-image diversity.

### Count estimation and assignment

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

### Representation quality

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

### How reliable are the gains?

The intervals below resample coarse classes with replacement 10,000 times after averaging over seeds. They measure sensitivity to which coarse classes are represented. They do not account for method selection or shared training data. Eight Cars classes are a particularly small sample.

| Joint minus control, percentage points | Cars mean [95% interval] | CIFAR mean [95% interval] |
|---|---:|---:|
| ACC vs DINO at matched counts | +3.49 [2.38, 4.79] | +1.21 [−0.29, 2.86] |
| ACC vs concatenation | +1.25 [−0.19, 2.67] | +0.04 [−0.05, 0.15] |
| mAP vs DINO | +4.98 [3.49, 6.31] | +11.37 [9.25, 13.48] |
| mAP vs concatenation | +0.95 [0.65, 1.33] | +1.70 [1.44, 1.98] |

The joint model beats concatenation on mAP in 8/8 and 20/20 coarse classes in each of the three seeds. It wins ACC in 5/8 and 7/20. On Cars, recomputing the Hungarian match without the scored image and requiring another supporting example reduces DINO, concatenation and joint ACC to 73.08, 76.52 and 79.08. Their ordering survives. The failure count goes from 29 for DINO to 19 for joint, but ksub alone has just 15. Class-macro coverage and total failure counts weight different events.

#### Which subclasses benefited?

Slurm audit 530472 reconstructed ACC and mAP from individual query records and verified every reported failure count for DINO, ksub, concatenation and joint under ordinary matched-count k-means. Relative to concatenation, joint improved mean AP for **161/196 Cars models and 95/100 CIFAR classes**. The tenth percentile across subclasses barely changed on Cars (56.70 to 56.65) and improved on CIFAR (67.72 to 69.54). Relative to DINO, joint recovered 13 previously missed Cars models but lost three. Relative to ksub alone it recovered three and lost seven. On CIFAR it recovered four and lost two relative to DINO, with no threshold crossings relative to ksub. See [Cars subclass data](results/summary/maskcon_new/by_subclass.csv) and [CIFAR subclass data](results/summary/cifar100/by_subclass.csv).

Two examples explain why retrieval and one-to-one assignment need separate scores.

- **CIFAR aquatic mammals.** Under matched counts, the seed-averaged matched fraction for otter rises from 40.8% with DINO to 89.8% with joint, while dolphin falls from 100% to 42%. The joint model still retrieves dolphins with 77.8% AP. An apparently correct count does not guarantee that each label gets its own group.
- **Cars Cab.** The count is correct in all three seeds. The Chevrolet Silverado 1500 Hybrid Crew Cab 2012 reaches 91.7% matched recovery but only 35.7% AP. The Silverado 2500HD Regular Cab 2012 reaches 25% recovery and 20.7% AP. The tiny validation support per model makes these diagnostic examples, not population estimates.

### What the controls ruled out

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

### Publication assessment

The strongest result is that a scale learned from the distribution of persistent branch sizes can transfer to new images through prediction, yielding more useful within-class rankings. The strongest challenge is that several simpler variants match or exceed individual assignment results. The closest conceptual overlap is [BuCSFR](https://openaccess.thecvf.com/content/ICCV2025/papers/Shi_Learning_Separable_Fine-Grained_Representation_via_Dendrogram_Construction_from_Coarse_Labels_ICCV_2025_paper.pdf), which already learns fine representations from bottom-up hierarchies. The [method note](METHOD.md) separates earlier ideas from the proposed contribution.

Before an ICML claim, freeze one shared recipe and a primary endpoint, hold the encoder and counts fixed across methods, and compare with BuCSFR, simple concatenation, ksub, and the strongest neighbor vote. Use unseen hierarchies and natural long tails, then score the official test sets once. Include a control that permutes pseudo-labels within coarse class while preserving occupancy, to isolate semantic information from dimensional expansion. No generation experiment was performed.

### Evidence and execution

- [Cars summary](results/summary/maskcon_new/summary.csv) and [CIFAR summary](results/summary/cifar100/summary.csv)
- [Cars paired effects](results/summary/maskcon_new/paired.csv) and [CIFAR paired effects](results/summary/cifar100/paired.csv)
- [Cars per class](results/summary/maskcon_new/per_class.csv) and [CIFAR per class](results/summary/cifar100/per_class.csv)
- [Reproduction commands](README.md) and [method, proof and references](METHOD.md)

Slurm jobs were 530291 for the baselines, 530301 and 530304 for geometry and hierarchy controls, 530306 and 530310 for the pilot forest and search, 530312 and 530326 for perturbations, 530314 for matched readouts, 530317 for contextual predictions, 530318 for resampling, 530343 for distillation, 530359 for probes, 530386 for ablations, 530429 for imbalance, and 530434 for the joint model. Reporting and synthetic tests used 530449 and 530450. All seven synthetic tests passed.

Early runs 530288, 530296 and 530300 encountered an import conflict or native numerical crashes. I corrected the imports, isolated workers, limited numerical threads and reran the affected experiments. A YAML null token in 530308 was also corrected and the stress test repeated as 530312. Partial pilot results are excluded. The code and outputs live under `codex_sprint`, with no changes to the existing training pipeline.

## Estimating subclass scale from persistent branches

### Question

Can the training set tell us which scale of visual similarity to preserve? A coarse class may have a conspicuous binary split and many smaller meaningful groups. A per-class silhouette maximum can pick either. The existing pooled silhouette estimator compensates by borrowing strength across classes, but each class gets only one vote, from a hard preliminary choice of K. Here each *branch* votes before any cut is made.

The representation hypothesis is separate. If the directions that distinguish persistent groups recur across perturbations, predicting those groups should improve the geometry seen by a simple clustering algorithm. A second source of targets comes from a size-regularized partition. These sources make different errors. Trees lock in early merges, while centroid partitions can waste multiple centers on a single group.

### Inputs and exclusions

The fitting inputs are aligned normalized DINOv3-L features and training coarse labels. The hybrid also takes the existing pooled a2f ksub vectors. Those vectors were learned at the repository's original estimated counts. They are held fixed here. This is a new post-processing head, with no end-to-end retraining of ksub. The pipeline uses no fine labels, true class counts, validation features or validation coarse labels to fit the embedding. Labels are required to choose the within-class clustering task and to score it. Fine-label supervision in the linear probes is an evaluation diagnostic only.

The official exclusions apply to every fit and score via `load_split`. Cars omits 211 conflicting images across the repository splits (98 train, 12 val). CIFAR-100 omits 90 (68 train, 5 val). Counts after exclusions are 7,231 train and 803 validation for Cars, and 44,932 train and 4,995 validation for CIFAR-100. No test images were read by the sprint experiments.

### Train-only inference

1. **Measure persistence.** For every training coarse class, build six Ward dendrograms on random halves of the DINO coordinates, renormalizing after projection. Use the same coordinate subset across classes for a given tree. For a non-leaf, non-root branch of size \(s\), let \(h_b\) be its creation height and \(h_d\) its parent's merge height. It votes at \(\log s\) with weight \(s\log^2(h_d/h_b)\). A branch survives a large relative range of merge costs if it forms well before its parent. Multiplying by size counts how many examples share that evidence. Squaring the lifetime is a heuristic.
2. **Estimate scale.** Normalize votes separately per class and tree. Sum Gaussian kernels in log size (standard deviation 0.12) on 512 geometrically spaced sizes from two through the largest non-root branch. Let \(m\) be the maximizing size. Use \(\hat K_c=\max(1,\operatorname{round}(n_c/m))\). The six-tree implementation abstains by raising an error for \(m<3\) or an inferred count above 120. The former guard follows the random-feature experiment. The latter is a computational limit for this sprint. Neither uses the true count. The raw diagnostic scripts expose the unguarded estimates.
3. **Cut without requiring exactly K groups.** For each node \(v\), let \(C_v=(s_v/m-1)^2\). Compare keeping it whole with paying the sum of its children's optimal costs. Take the smaller at every node. The recurrence exactly minimizes the sum of costs over cuts of that tree because every cut either selects the node or partitions both child subtrees. In the main setting the cost depends on size only, with the geometry encoded in the tree. The scatter ablation adds a within-node sum of squared deviations divided by mass. Each cut gives disjoint pseudo-labels across coarse classes.
4. **Repair a separate partition.** On unit-normalized concatenated DINO and ksub features, fit k-means with the same estimated counts. For labels \(g_i\), group sums \(S_j\), sizes \(n_j\) and \(u=n_c/\hat K_c\), maximize

   \[
   \sum_j \lVert S_j\rVert_2 - \frac{0.12}{u}\sum_j(n_j-u)^2 .
   \]

   A move merges a pair and splits a disjoint group by binary k-means, preserving the count. The score gain is additive for disjoint groups. For each eligible split, try its best feasible merge. Take a positive-gain move and accept subsequent synchronous reassignments only on strict improvement with all centers occupied. Use three starts of five k-means initializations and at most ten outer moves. This is local search. New examples use cosine nearest centroids without a validation quota.
5. **Predict targets.** Fit a linear ridge map to the concatenated one-hot tree cuts using DINO. Fit another to the coarse and repaired one-hot targets using the normalized concatenation \(z\) of DINO and ksub. Each penalty is the average eigenvalue of its input Gram matrix \(X^TX\). Use query predictions directly. Training predictions use \((\hat y_i-H_{ii}y_i)/(1-H_{ii})\), where \(H=X(X^TX+\lambda I)^{-1}X^T\). This removes the direct self-contribution under **fixed** pseudo-labels and penalty. The tree and cluster construction still sees that example.
6. **Keep the input recoverable.** Rectify each score block and normalize it separately. Write \(c\) for coarse scores and \(v\) for the normalized concatenation of the two normalized fine blocks. The joint output is \(\operatorname{norm}[z,0.5c,0.6v]\). A query needs only the two base embeddings and fitted linear maps. The benchmark implementation refits the maps for each seed. The two-target method is in [joint.py](joint.py).

### Non-collapse and limitations

Renormalizing the first block exactly recovers \(z\) for unit inputs up to floating-point error. More strongly, the norm of the first block is at least \(a=(1+0.5^2+0.6^2)^{-1/2}\). For unit inputs \(z,w\) and their output first-block norms \(r,s\), the squared distance between the first blocks equals \((r-s)^2+rs\lVert z-w\rVert^2\). Output distances therefore retain at least \(a^2\) times the squared input distances. This guarantees separation of distinct base vectors, without guaranteeing desirable neighborhoods, subclass variance, or balanced assignment. We check those empirically.

The estimator assumes a repeated group size, which can be wrong even for clean, well-separated groups. Equal mass does not identify a semantic level in an arbitrary hierarchy. The adaptive control uses a log-Gaussian prior around the shared mode and switches to local peaks when median absolute log deviation exceeds 0.12. This is exploratory. The train perturbations reduce all subclasses of a given coarse class at the same expected rate. Within-class long tails require a separate study.

### Why the distance ratios can improve without higher probe accuracy

When all three blocks are nonzero, the joint cosine is exactly

\[
\frac{\langle z_i,z_j\rangle + 0.25\langle c_i,c_j\rangle
+0.36\langle v_i,v_j\rangle}{1.61}.
\]

The new directions collectively account for about 38% of the cosine weight. For a pair of different models of the same body type, the coarse scores should agree while the predicted fine scores may disagree. For a pair of the same model, both should tend to agree. This can change the ranking without adding new visual information. It can also amplify a mistake when both pseudo-label sets confuse the same models. If a score block is entirely nonpositive, rectification and normalization leave it zero and the fixed-denominator expression no longer holds. The distance lower bound still holds.

A key open control is whether the effect depends on recovering a semantic scale. A future study should keep the ridge fit and the cosine weights unchanged and use deliberately coarser and finer tree cuts, plus occupancy-preserving random cuts. Hold the readout counts identical in every arm. If the retrieval gain survives label permutations, the semantic interpretation would be weakened.

### Computational scope

Pairwise Ward distance construction on six half-dimensional views takes work proportional to the sum of squared coarse-class sample counts times the feature dimension and number of views. Each worker materializes a quadratic distance array for one tree at a time. The ridge implementation uses a dense feature-by-feature Gram inverse. The pseudo-label encoding is dense in the training set size times the total number of groups across trees. No part of the one-hour experiment establishes that this implementation scales to a single coarse class containing hundreds of thousands of images. An approximate hierarchy would need a separate comparison.

### Closest work and the remaining novelty question

- [FALCON, ICML 2024](https://proceedings.mlr.press/v235/grcic24a.html) learns fine classes and their relations to coarse labels. The repository's implementation uses a total class count, so its numbers are outside the strict unknown-count comparison.
- [Shi et al., ICCV 2025, BuCSFR](https://openaccess.thecvf.com/content/ICCV2025/papers/Shi_Learning_Separable_Fine-Grained_Representation_via_Dendrogram_Construction_from_Coarse_Labels_ICCV_2025_paper.pdf) already constructs a bottom-up hierarchy without a specified cluster count and uses its prototypes for contrastive training. A broad claim of discovering subclasses via dendrograms would be untenable.
- [HDBSCAN hierarchy extraction](https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html) motivates comparing branch stability across scales. This experiment uses Ward merge heights and pools branch **sizes** before choosing a cut. It does not use HDBSCAN density stability.
- [Deep Clustering With Consensus Representations](https://arxiv.org/abs/2210.07063) is relevant prior work for learning from several clusterings. [Asano et al.](https://arxiv.org/abs/1911.05371) use balanced self-labeling. [Balanced k-means revisited](https://www.aimspress.com/article/doi/10.3934/aci.2023008) discusses the balance versus distortion tradeoff.
- [Radenović et al.](https://cmp.felk.cvut.cz/~chum/papers/Radenovic-PAMI19.pdf) motivate learning a whitening transform from matched pairs. Approximating those pairs by within-class nearest neighbors here did not consistently improve assignments.

The candidate contribution is **cross-class estimation of subclass size from a distribution of persistent branch votes, coupled to pseudo-label prediction at that scale**. The nearest prior local work is the repository's pooled K rule in [EXPERIMENT_KSUB.md](../docs/EXPERIMENT_KSUB.md). No priority claim follows from this targeted search. A comparison to BuCSFR under the same encoder, labels and readout remains essential.

## Unknown-count subclass discovery on DINOv3-L

All experiments are exploratory validation runs on Cars `maskcon_new` and CIFAR-100. See [the findings](REPORT.md). The Slurm scripts use the existing diffusion environment and the cached artifacts listed in [configs/data.yaml](configs/data.yaml). Use the repository root as the working directory. Scripts write under `codex_sprint`. Rerunning the same configuration replaces its results.

### Reproduction

The shortest route to the two-target embedding is `sbatch codex_sprint/matched.sh joint`. It reads the clean DINOv3-L and unknown-count pooled a2f ksub caches for each seed. The new head takes no fine labels and does not require the original prototype assignments. The two input encoders must be available for new images. Validation coarse labels are used to choose the clustering task, never to embed queries.

For the report, submit the following from the repository root. Each non-test array uses task 0 for Cars and task 1 for CIFAR-100.

```bash
sbatch codex_sprint/check.sh
sbatch codex_sprint/validate.sh baselines
sbatch codex_sprint/matched.sh matched
sbatch codex_sprint/matched.sh context
sbatch codex_sprint/matched.sh resample
sbatch codex_sprint/matched.sh distill
sbatch codex_sprint/matched.sh ablation
sbatch codex_sprint/matched.sh joint
sbatch codex_sprint/stability.sh robust
sbatch codex_sprint/adaptive.sh
sbatch codex_sprint/probes.sh
sbatch codex_sprint/tail.sh
```

After the arrays finish, submit `sbatch codex_sprint/summary.sh`, then `sbatch codex_sprint/audit.sh` after the summary finishes. Supplementary single-seed explorations use `sbatch codex_sprint/validate.sh NAME` with `refine`, `hierarchy`, `forest` or `search`.

### How the methods fit together

- [forest.py](forest.py) estimates the shared mass and cuts trees. It also fits an inductive ridge head to predict the cut memberships. [mass.py](mass.py) contains the density calculation.
- [partition.py](partition.py) searches for a better allocation of a fixed number of centroids using split and merge moves. The `split` readout uses this search. The `kmeans` readout fits ordinary train k-means with ten initializations and predicts by cosine similarity to normalized centroids.
- [distill.py](distill.py) predicts the repaired assignments. [joint.py](joint.py) combines tree and repaired targets in one embedding. [context.py](context.py) and [geometry.py](geometry.py) implement competing alternatives.
- [matched.py](matched.py) runs matched comparisons. [validate.py](validate.py) runs baselines and pilot experiments. [metrics/eval](metrics/eval) contains scoring, aggregation and plotting. The code reads only train and val feature CSVs, using the repository split loader and label-specific exclusion lists.
- [stability.py](stability.py) and [adaptive.py](adaptive.py) test mass estimation on perturbed training sets. [tail.py](tail.py) repeats the sampling rule in `scripts/compare_k_estimators.py`. [probes.py](probes.py) runs a separate evaluation-only probe with the repository classifier.

### Using the joint representation

Within a sprint Python script, pass aligned, row-normalized float32 arrays for the same training and query images from both encoders. Use a one-dimensional array of training coarse IDs. The following is the API used by the jobs.

```python
from joint import joint

(z_train, z_query), counts = joint(
    (dino_train, dino_query), (ksub_train, ksub_query),
    coarse_train, seed=0, workers=8,
    forest={"trees": 6, "fraction": 0.5},
    coarse=0.5, fine=0.6, strength=0.12, penalty=1.0,
)
```

The embedding coordinates depend on the training trees and pseudo-labels. Fit both arrays together and use the returned training gallery for retrieval. The runner fits a new model per seed. Never compare coordinates from separately fitted seeds. The baseline for a new study should include normalized feature concatenation with exactly the same count dictionary.

### Output guide

`results/<experiment>/<labels>/` contains run metadata and class-level CSVs. The paired experiments also save compact validation assignment tables with fine IDs for downstream evaluation. Each run records the repository revision. Sprint files were uncommitted during the runs, so preserve the folder alongside that revision. Matched runs also record hashes of the Python files at launch. Some files changed during the sprint.

`results/summary/<labels>/` contains the following tables.

| File | Contents |
| --- | --- |
| summary.csv | Class-macro averages over seeds and seed variation |
| by_seed.csv, per_class.csv | Breakdown by seed or coarse class |
| paired.csv | Paired differences against matched baselines and class-resampling intervals |
| probes.csv | Fine linear probe by seed |
| robust.csv, adaptive.csv, tail.csv | Train perturbations and the repository imbalance control |

The assignment tables include evaluation labels. Keep them out of training. No feature caches, third-party weights, checkpoints or raw images are copied into this directory. The fitted arrays are recomputed by the scripts.

### Verification

The sprint ran against repository revision `cad520f`. The two PNG plots are generated files, ignored by the repository's existing image rule. The summary job recreates both from the saved tables. The audit job writes `by_subclass.csv` in each summary folder and verifies the counts and query-level metrics for the matched k-means controls. All scripts assume the repository's existing data and feature caches. None of the Slurm commands trains or downloads a backbone.

The score columns `ap`, `retrieval`, `loo_match`, `stability` and `failures` are blank for the original pooled baselines because those pilot runs did not write query-level assignments. Compare these columns using the matched-count runs. The sample ID and fine ID columns in the evaluation outputs are dataset metadata, not inputs to the estimators. The files are for local research use.

The checksum list in `ARTIFACTS.sha256` covers sprint code, configs, write-ups and summary files at handoff. Verify it from the repository root with `sha256sum --check codex_sprint/ARTIFACTS.sha256`. Regenerating results or editing the report can change the hashes.

