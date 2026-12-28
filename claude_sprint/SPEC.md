# Cross-class relational subclass discovery (sprint, 21 Dec 2026)

Setting: coarse labels only, K_c unknown. Cars `maskcon_new` and CIFAR-100, frozen DINOv3-L, **val only** (test is not read). Conflicting images
excluded (`load_split`: Cars 211, CIFAR-100 90 over all splits). Fine labels are used for scoring, and in the arms marked *oracle* (diagnostics, never methods).

**Hypothesis.** The directions that separate subclasses are shared across coarse classes (whitening a class by the *other* classes removed subclass
signal, docs/EXPERIMENT_CSPEC.md). So a similarity learned on the other classes can check class c's grouping without having seen class c's mistakes.

## Step 1: ceiling test (written before any run)
Linear similarity (PLDA): S_w = within-group, S_b = between-group scatter; z = the posterior mean of the group variable in the space whitened by S_w.
| arm | groups that give S_w, S_b |
|---|---|
| `dino` | none (reference) |
| `views` | S_w = spread of the 8 cached augmented views of one image; no S_b (whitening only) |
| `cross_oracle` | true subclasses of the *other* coarse classes (diagnostic) |
| `self_oracle` | true subclasses of the class itself (diagnostic, upper bound) |
| `cross_pseudo` | k-means clusters of the other classes (pooled K-hat) |
| `self_pseudo` | k-means clusters of the class itself (control: own mistakes) |

Scores per coarse class, macro: ACC own (k-means fitted on train, val to the nearest centroid) with the repo's pooled K-hat (primary) and with true K
(diagnostic), and mAP of same-subclass retrieval (val queries, train gallery; no K). Seeds 0-2. Paired bootstrap over val images against `dino`.

**Rules.** (a) If `cross_oracle` does not beat `dino` on mAP with a CI above 0 on Cars, the hypothesis is dead. (b) `cross_pseudo` must beat both `dino` and
`self_pseudo` on mAP on both datasets for the cross-class check to be worth training. ACC is reported next to it: tighter geometry without ACC is not a win.

### Step 1 result, Cars (job 530319)
Rule (a) passes, weakly: `cross_oracle` mAP +0.034 [0.029, 0.039], but ACC own only +0.010 [-0.008, 0.028] (ridge 1). `cross_pseudo` mAP +0.016 [0.012, 0.020],
ACC +0.006 (CI over 0), above `self_pseudo` (mAP +0.001). View whitening does not help. A shared linear similarity is at best a component.

## Step 2: agreement across views and resamples (written before any run)
Which label-free grouping of the train images has the cleanest pairs, before any training? Per class, in the DINO space and in the `cross_pseudo` space (ridge 1),
all with the same pooled K-hat: `kmeans`, `diffusion` (repo), and `cons_*` = co-association A_ij over 60 k-means runs, each on a random 80% of the images
with k drawn from [K-hat, 2 K-hat], cut into K-hat groups by the repo's diffusion clustering of A. `cons_clean` uses the clean features in every run,
`cons_views` a random augmented view per run (a pair must stay together under augmentation).
Scored on val (each image joins the group with the nearest mean, primary) and on the train partition itself (more images, less noise; nothing is fitted to fine labels).
Also: precision of "same" pairs (A >= 0.9) and of "different" pairs (A = 0) against the pairs k-means gives.
**Rule.** The grouping used as training target is the one with the highest val ACC averaged over the two datasets; ties within 0.005 go to the simpler one.

## Step 3: training on settled pairs only (written before any training run; step 2 known for Cars seed 0 only)
ksub trains every pair on its own current clusters. Here the target of a pair is fixed evidence from outside the head: A = co-association over augmented views and
resamples, in the space learned on the *other* coarse classes. A >= 0.9 attracts, A = 0 repels, everything between is left out of the loss, so the shared
head decides those pairs from what it learned elsewhere. Same head, temperatures, coarse weight and variance floor as ksub; inputs are clean features or
cached augmented views; no prototypes. K-hat only sets the size of the k-means runs behind A (and the readout).

Arms: `agree` (the method); `agree_dino` (A in the DINO space: no cross-class similarity); `agree_noaug` (clean inputs); `soft` (A as weights, no abstention);
`partition` (hard diffusion clusters as targets). References under the same readouts: DINO, ksub a2f (pooled), exemplar ksub.
Readouts, both with the pooled K-hat: k-means (`km`) and diffusion maps (`diff`), val images to the nearest group mean.

**Primary:** val ACC, and mAP. Each embedding is compared with each reference *under both readouts*; the reference value to beat on a dataset is the
best reference x readout. **Success:** `agree` beats that value with a paired 95% CI above 0 on Cars and is not below it on CIFAR-100 (CI entirely below 0),
with one readout used for both datasets. An ingredient is credited only if removing it lowers ACC or mAP with a CI that excludes 0. Reported against collapse:
variance ratio, effective rank, spread, coverage, coarse kNN. Not tuned: `same` 0.9, `different` 0, 3000 steps.

## Step 4: number of subclasses from the other classes (written before any run; prompted by CIFAR-100, where the pooled K-hat is 6 for every class)
One level of similarity for the whole dataset instead of one subclass *size* (pooled K-hat assumes equal sizes). Average-linkage tree of each class on the
PLDA log-likelihood ratio "same subclass vs different", the PLDA model fitted on the other classes' groups. Class c is cut at the median of the
heights that reproduce the other classes' group counts. The counts start from an existing label-free estimate and are updated until they stop changing (max 10
rounds). Prior evidence against: pooling geometric quantities in the DINO space failed on Cars (docs/EXPERIMENT_KSUB.md, K err 4-12).
Starts: `pooled` (repo), `silhouette` (repo, per class, bad outliers), `ten` (K = 10 everywhere, uninformed), and `true` (diagnostic: are heights shared at all?).
Reported: K err at the first and last round, ACC of k-means and diffusion with the resulting K. **Rule:** useful if from `silhouette` or `ten` it reaches a K err not above
pooled K-hat's on both datasets. If even `true` gives a larger K err than pooled, heights are not shared between classes and the idea stops.

## Step 5: iterating the cross-class similarity, training-free (written before any run; exploratory)
Step 2 on Cars: the best grouping is diffusion clustering in the space learned on the other classes. Do better groups give a better space? Round 0 = DINO; round r: every
class gets the PLDA space fitted on the other classes' round r-1 groups (diffusion clusters, pooled K-hat), then is re-clustered in it. A class never contributes to its own space.
Rounds 1-4. Controls: `self` (the class's own groups included), `oracle` (true groups of the other classes: ceiling). Inputs: clean features, or the mean of clean and
the 8 cached views (`avg`; val images have no cached views and stay clean). Scores: val ACC (primary), train ACC, mAP. Pre-chosen reading: round 3, clean input.
**Rule.** Round 3 is a method candidate if it beats DINO + diffusion on val ACC with a CI above 0 on one dataset and is not below on the other.

### Results so far (Cars; interim)
Step 3: `agree` ties the best reference (exemplar ksub, two of its three seeds scored so far), so no success. Abstention is not credited: `soft` is level with `agree`.
Step 4: stops. From the *true* counts the shared height gives K err 7.25 on Cars (pooled K-hat 1.5 on that seed): merge heights are not shared between classes.

## Step 6: chained targets in the cross-class space (written before any run, after seeing steps 3 and 5 on Cars: exploratory, the last arms of the sprint)
Exemplar ksub trains on similarity chained through the kNN graph of the DINO space. `chain_cross`: the same target, the graph built in the space of step 5, round 2
(similarity learned on the other classes' groups). `chain_dino`: the same trainer and target in the DINO space, so the pair isolates the cross-class similarity.
9 steps as exemplar M2 on both datasets, soft weights, no abstention, everything else as step 3. Seeds 0-2. **Success rule: that of step 3.** The cross-class similarity is
credited only if `chain_cross` beats `chain_dino` on ACC or mAP with a CI above 0 on both datasets.

## Step 7: one space for both datasets (added after seeing steps 5-6 on val: post hoc, needs confirmation on data not used here)
CIFAR-100 contradicts the cross-class hypothesis: iterating the other classes' similarity lowers mAP (0.765 -> 0.730 by round 4), while on Cars it raises it. Car body types
share makes; CIFAR superclasses share little. In step 5 the control `self` (the similarity fitted on every class's groups, own class included) raised mAP and
diffusion ACC on both. `chain_all`: step 6 with that space, 2 rounds, nothing else changed. Success rule as step 3, one readout for both datasets.
Credited only if it beats `chain_dino` on both datasets (ACC or mAP, CI above 0). Known risk: `self` can confirm a class's own wrong groups.

### CIFAR-100, step 1 (seed 0)
The hypothesis is **refuted** on CIFAR-100: `cross_oracle` (true labels of the other superclasses) lowers mAP by 0.061 [0.058, 0.064] and ACC by 0.049. It holds on Cars only.

## Step 8: can the data say whether to share? (written before any run)
Transfer score, label-free: over coarse classes c, mean gain in mAP of retrieving c's *own pseudo-groups* (diffusion, DINO space, pooled K-hat) in the space learned on the
other classes, against DINO cosine (train images query train images). **Rule:** share across classes (`cross`) if the score is above 0, else do not. Correct outcome: above 0 on Cars, below 0 on
CIFAR-100, on all seeds. Known bias: the groups come from the DINO space, so the score is biased towards "do not share". Two datasets can refute this rule, not establish it.

### Step 8 result (job 530422): the rule is right on both datasets and all three seeds
Score Cars +0.0083 / +0.0071 / +0.0072 (true mAP gain about +0.020), CIFAR-100 -0.053 / -0.053 / -0.052 (true -0.053). Correlation of score and true gain over classes:
0.34-0.44 on Cars (8 classes), 0.90-0.91 on CIFAR-100 (20).
**Gated method, fixed now, before the CIFAR-100 chain runs are read beyond `chain_cross` seed 0:** `chain_cross` where the score is above 0 (Cars), `chain_dino` where it is below (CIFAR-100).

## Step 9: check of the Cars result on other images (written before the run)
9 trained arms were scored on the same 803 val images, so the best one is partly selected. The same embeddings are scored on the train images: k-means and
diffusion groups (pooled K-hat) of the train z against the hidden subclasses (Cars 7,231, CIFAR-100 44,932 images). Training used no fine labels and no trained arm was
chosen on these numbers (step 5's train ACC was seen before the space of step 6 was chosen). `chain_cross` is confirmed if its ACC beats the best reference x readout with a CI above 0 on Cars,
and the cross-class similarity if it also beats `chain_dino` under the same readout. This is transductive: it does not replace the held-out test split.

## Step 10: mechanism (diagnostic with fine labels and makes, written before the run)
If the gain on Cars comes from styling shared between body types, `chain_cross` minus `chain_dino` (train-image groups of step 9, k-means) is larger for subclasses whose make
has many images in the *other* body types. Reported: the gain for subclasses above / below the median of that count, with a bootstrap over subclasses.

### Step 10 result: the explanation is not supported
Gain for makes common elsewhere +0.020, rare elsewhere +0.015, difference +0.005 [-0.040, 0.049]; Spearman -0.01. `chain_cross` is above `chain_dino` in 8 of 8 body types.
Resampling *subclasses* gives much wider intervals than resampling images, so the headline comparisons are repeated that way (step 11, same embeddings, no new arm).

## Final status
All reference seeds are now scored. Results of every step, with the decision each rule gives, are in REPORT.md.

## Step 11: Living-17 and Entity-30, the go / no-go (22 Dec 2026; written before any sprint code read these datasets)
Method and gate frozen: `chain_cross` / `chain_dino` of step 6, transfer score of step 8, pooled K-hat, 3000 steps, seeds 0-2; batch shape as each benchmark's ksub config.
One forced change: BREEDS has no cached augmented views, so the head trains without augmentation. To keep one recipe, Cars and CIFAR-100 are rerun the same way
(arms `chain_cross_na`, `chain_dino_na`). The transfer score uses at most 2,500 random query images per class (classes of Cars and CIFAR-100 are smaller, so step 8 is unchanged).
**Prediction (from the class lists only):** score below 0 on both. Their superclasses (salamander, spider, bear, ...) differ in kind, as in CIFAR-100; Cars body types do not.
**Rules.** (a) The gate is right on a dataset if the sign of the seed-mean score equals the sign of the mAP difference `chain_cross_na` - `chain_dino_na` on val, whose CI must exclude 0
(else: undecided). (b) A dataset gains if the arm the gate selects beats the best reference x readout in val ACC with a CI above 0, step 3's rule.
**Drop the idea if the gate is wrong on either dataset, or if neither dataset gains.** Conflicting images excluded; val and train only.

### Step 11 result: drop
(a) Gate: CIFAR-100 and Cars right, Living-17 undecided, **Entity-30 wrong** (score -0.013 to -0.015, but sharing raises val mAP by 0.0036 [0.0032, 0.0041]).
(b) Neither BREEDS dataset gains. The idea is dropped by the rule. Details: REPORT.md. (Entity-30 reference job 530452 timed out before exemplar ksub; rerun as 530689.)
