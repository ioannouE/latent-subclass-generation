# Frozen DINOv3-L · cluster placement and count selection

All 24 CPU tasks in array 532956 completed. Report 533545 replaces failed report 532966. Work stays separate from the [image-training run](../original_bucsfr/README.md) and [Phase B heads](../README.md).

## Questions

1. At true K, how well does each method place clusters on the same features?
2. When all methods get the K selected by the BuCSFR threshold, how does their placement compare?
3. Keeping placement fixed, how do the threshold, KSub pooled, and persistent Ward counts affect accuracy?
4. For the combined comparison, compare BuCSFR at threshold, KSub initialization and soft prototypes at pooled K, and sprint prototype search at persistent Ward K.

The comparisons isolate components. No learned KSub head, Joint representation or BuCSFR contrastive training is used. KSub's initialization is k-means. The sprint search is the size-regularized prototype component applied directly to DINO. The native Ward linkage row provides a separate hierarchical control.

## Protocol

[Configuration](experiment.yaml) fixes Cars (maskcon_new), CIFAR-100, Living-17 and Entity-30, seeds 0–2, and the iteration 2 split loader with its exclusions. Parent labels delimit independent fits and query assignments. All methods use the same normalized training rows in each space. Score validation and the previously inspected test set separately. The test comparison is exploratory. Count selection and fitting use no query features or fine assignments.

The primary input is 1024-dimensional DINOv3-L. A sensitivity analysis fits global randomized PCA-128 on training features alone and normalizes transformed vectors again. Its random state is always zero. The two cached count controls are held fixed at the original training estimates in both spaces. BuCSFR recomputes its threshold in each space. The native DINO case changes the dimension in the coding formula from 128 to 1024. The PCA case preserves 128 but changes the geometry. Neither emulates an evolving learned projection.

### Nested BuCSFR merge rule

Start once per parent with sklearn k-means, five starts, at most 20 iterations, using the task seed. Use the released initial cluster budgets and strict thresholds for Cars (125, 1.1) and CIFAR (25, 2.0). Both BREEDS datasets inherit the CIFAR settings. These budgets carry prior information. They are fixed across seeds and never adjusted based on evaluation.

For a group of n normalized rows X in dimension d, use L = (n+d)/2 log2 det(I + d XᵀX/(16n)). For a pair compute I = L(A)+L(B)−L(A∪B). Rank by decreasing I/L(smaller group), using group size and the later index on ties as in the release. A positive ratio above 1/T is equivalent to the [authors' criterion](https://github.com/BeCarefulOfYournaoke/BuCSFR/blob/8f4da24806ed30662ab9be33e377d9b32b5f2cd9/utils/utils.py#L257-L337). Stop at the first rejection for the threshold cut, or at one cluster if all merges pass. The heap updates only pairs involving the new union. Length uses float64 Cholesky and the smaller Gram matrix.

Save the path all the way to one cluster, without restarting k-means or updating embeddings. The upstream implementation refits k-means between epochs. This nested diagnostic deliberately removes that step. The oracle count, from the project hierarchy, indexes the path only for the true-K comparison. Other forced cuts may also continue past threshold. If no pair has positive information, forced cuts choose the largest signed reciprocal. The nonpositive column counts those extensions. The threshold cut never uses one. Identical counts reuse identical predictions within a placement.

### Placement and scoring

* bucsfr takes means of the surviving training groups.
* ksub_init calls the repository's ten-start init_prototypes. ksub_soft calls soft_prototypes with its default within-parent PCA-50 mixture and responsibility-weighted feature means.
* sprint_search calls the iteration 2 split-merge optimizer, strength 0.12. ward_linkage builds a Euclidean Ward tree on normalized rows.
* All five assign queries by cosine to normalized training centers within the known parent. The true count is supplied as a diagnostic budget only. The other budgets use the first rejected merge, cached training-only pooled silhouette estimates or persistent Ward estimates. No fallback occurred in the reused estimates.

[Report](report.py) verifies split IDs, input and output hashes, per-query metrics, equal-count predictions and threshold stopping. The full-DINO KSub initialization at persistent counts is compared with archived DINO predictions. For missing BREEDS validation archives, the audit checks query IDs and parents before applying the training centroids saved with the test readout to validation features. The source for each check is recorded in replay.csv. Reported accuracy uses Hungarian matching within each query parent. Coverage is the fraction of subclasses with at least half of their queries correctly matched. Tables average parents equally before averaging seeds. Seed ARI compares partitions of the same queries across seed pairs. Paired 95% intervals use 10,000 resampled parents after seed averaging, unadjusted. Retrieval metrics are shared by all methods on fixed features.

## Outputs and reproduction

Results are written under results/dDIM/DATASET/sSEED. predictions.npz contains ordered train IDs and parents, query IDs and parents in validation then test order, split lengths, the parent-by-count budget matrix and predictions indexed by count, placement, query in YAML order. tree_C.npz stores initial assignments in training order within C and merge rows (left node, right node, reciprocal score). New nodes are numbered from the initial cluster count. The report writes results/REPORT.md, classes.csv, seeds.csv, summary.csv, paired.csv and replay.csv. Only compare complete seed sets.

From the project root using a clean output location and the diffusion environment:

```bash
dir=codex_sprint/benchmarking_sota/frozen_cuts
python -B -m pytest -p no:cacheprovider -q "$dir/test_merge_rule.py"
PYTHONPATH="$dir/../original_bucsfr/deps:$dir/../original_bucsfr/upstream" python -B "$dir/check_upstream.py"
array=$(sbatch --parsable "$dir/run.sh")
sbatch --dependency=afterok:$array "$dir/report.sh"
```

The parity check requires the pinned upstream checkout and FAISS from the separate image experiment. The main array does not. Early tasks emitted a read-only NumPy mapping warning when creating PyTorch tensors. Neither KSub routine writes to its input. Later workers explicitly copy read-only inputs. Per-task manifests record the source hashes.
