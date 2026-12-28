# Estimating subclass scale from persistent branches

## Question

Can the training set tell us which scale of visual similarity to preserve? A coarse class may have a conspicuous binary split and many smaller meaningful groups. A per-class silhouette maximum can pick either. The existing pooled silhouette estimator compensates by borrowing strength across classes, but each class gets only one vote, from a hard preliminary choice of K. Here each *branch* votes before any cut is made.

The representation hypothesis is separate. If the directions that distinguish persistent groups recur across perturbations, predicting those groups should improve the geometry seen by a simple clustering algorithm. A second source of targets comes from a size-regularized partition. These sources make different errors. Trees lock in early merges, while centroid partitions can waste multiple centers on a single group.

## Inputs and exclusions

The fitting inputs are aligned normalized DINOv3-L features and training coarse labels. The hybrid also takes the existing pooled a2f ksub vectors. Those vectors were learned at the repository's original estimated counts. They are held fixed here. This is a new post-processing head, with no end-to-end retraining of ksub. The pipeline uses no fine labels, true class counts, validation features or validation coarse labels to fit the embedding. Labels are required to choose the within-class clustering task and to score it. Fine-label supervision in the linear probes is an evaluation diagnostic only.

The official exclusions apply to every fit and score via `load_split`. Cars omits 211 conflicting images across the repository splits (98 train, 12 val). CIFAR-100 omits 90 (68 train, 5 val). Counts after exclusions are 7,231 train and 803 validation for Cars, and 44,932 train and 4,995 validation for CIFAR-100. No test images were read by the sprint experiments.

## Train-only inference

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

## Non-collapse and limitations

Renormalizing the first block exactly recovers \(z\) for unit inputs up to floating-point error. More strongly, the norm of the first block is at least \(a=(1+0.5^2+0.6^2)^{-1/2}\). For unit inputs \(z,w\) and their output first-block norms \(r,s\), the squared distance between the first blocks equals \((r-s)^2+rs\lVert z-w\rVert^2\). Output distances therefore retain at least \(a^2\) times the squared input distances. This guarantees separation of distinct base vectors, without guaranteeing desirable neighborhoods, subclass variance, or balanced assignment. We check those empirically.

The estimator assumes a repeated group size, which can be wrong even for clean, well-separated groups. Equal mass does not identify a semantic level in an arbitrary hierarchy. The adaptive control uses a log-Gaussian prior around the shared mode and switches to local peaks when median absolute log deviation exceeds 0.12. This is exploratory. The train perturbations reduce all subclasses of a given coarse class at the same expected rate. Within-class long tails require a separate study.

## Why the distance ratios can improve without higher probe accuracy

When all three blocks are nonzero, the joint cosine is exactly

\[
\frac{\langle z_i,z_j\rangle + 0.25\langle c_i,c_j\rangle
+0.36\langle v_i,v_j\rangle}{1.61}.
\]

The new directions collectively account for about 38% of the cosine weight. For a pair of different models of the same body type, the coarse scores should agree while the predicted fine scores may disagree. For a pair of the same model, both should tend to agree. This can change the ranking without adding new visual information. It can also amplify a mistake when both pseudo-label sets confuse the same models. If a score block is entirely nonpositive, rectification and normalization leave it zero and the fixed-denominator expression no longer holds. The distance lower bound still holds.

A key open control is whether the effect depends on recovering a semantic scale. A future study should keep the ridge fit and the cosine weights unchanged and use deliberately coarser and finer tree cuts, plus occupancy-preserving random cuts. Hold the readout counts identical in every arm. If the retrieval gain survives label permutations, the semantic interpretation would be weakened.

## Computational scope

Pairwise Ward distance construction on six half-dimensional views takes work proportional to the sum of squared coarse-class sample counts times the feature dimension and number of views. Each worker materializes a quadratic distance array for one tree at a time. The ridge implementation uses a dense feature-by-feature Gram inverse. The pseudo-label encoding is dense in the training set size times the total number of groups across trees. No part of the one-hour experiment establishes that this implementation scales to a single coarse class containing hundreds of thousands of images. An approximate hierarchy would need a separate comparison.

## Closest work and the remaining novelty question

- [FALCON, ICML 2024](https://proceedings.mlr.press/v235/grcic24a.html) learns fine classes and their relations to coarse labels. The repository's implementation uses a total class count, so its numbers are outside the strict unknown-count comparison.
- [Shi et al., ICCV 2025, BuCSFR](https://openaccess.thecvf.com/content/ICCV2025/papers/Shi_Learning_Separable_Fine-Grained_Representation_via_Dendrogram_Construction_from_Coarse_Labels_ICCV_2025_paper.pdf) already constructs a bottom-up hierarchy without a specified cluster count and uses its prototypes for contrastive training. A broad claim of discovering subclasses via dendrograms would be untenable.
- [HDBSCAN hierarchy extraction](https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html) motivates comparing branch stability across scales. This experiment uses Ward merge heights and pools branch **sizes** before choosing a cut. It does not use HDBSCAN density stability.
- [Deep Clustering With Consensus Representations](https://arxiv.org/abs/2210.07063) is relevant prior work for learning from several clusterings. [Asano et al.](https://arxiv.org/abs/1911.05371) use balanced self-labeling. [Balanced k-means revisited](https://www.aimspress.com/article/doi/10.3934/aci.2023008) discusses the balance versus distortion tradeoff.
- [Radenović et al.](https://cmp.felk.cvut.cz/~chum/papers/Radenovic-PAMI19.pdf) motivate learning a whitening transform from matched pairs. Approximating those pairs by within-class nearest neighbors here did not consistently improve assignments.

The candidate contribution is **cross-class estimation of subclass size from a distribution of persistent branch votes, coupled to pseudo-label prediction at that scale**. The nearest prior local work is the repository's pooled K rule in [EXPERIMENT_KSUB.md](../docs/EXPERIMENT_KSUB.md). No priority claim follows from this targeted search. A comparison to BuCSFR under the same encoder, labels and readout remains essential.
