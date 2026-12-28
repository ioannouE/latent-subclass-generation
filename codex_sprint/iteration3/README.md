# Phase 3A · Representation mechanism ablations

Validation only on Cars (maskcon_new) and CIFAR-100. Seeds 0, 1, 2. No test access, encoder training, generation or tuning. The train and validation files come from the original split loader with its exclusions. Stage 3B and alternative count estimators are outside this run.

## Protocol

Reuse the [iteration 2 settings](../iteration2/configs/experiment.yaml), frozen normalized DINOv3-L features, cached original pooled a2f KSub and training-only Ward counts and tree cuts. The KSub head itself takes DINO features as input. The KSub-only control removes the direct DINO path and still needs the backbone. All arms share tree cuts built from training DINO. No fine labels enter prediction. Validation parent labels select the clustering and retrieval problem only.

The base is a unit vector. For two inputs, concatenate unit DINO and KSub with equal weights and normalize. Ridge regression uses the original scaled penalty of 1, leave-one-out predictions for the training gallery and full train fits for validation. Each embedding appends a normalized parent prediction weighted by 0.5 and, where specified, a normalized fine block weighted by 0.6. Normalize again after concatenation. Joint votes concatenate individually normalized tree and prototype predictions with equal weights. Prototype targets use the same size-regularized spherical split-merge search with strength 0.12. The two single-input arms recompute prototypes in the retained feature space, so their effect includes changing both input and teacher. The controls compare complete pipelines.

| Arm | Inputs and changes |
|---|---|
| dino, pooled, pooled_concat | Unchanged [pilot](../iteration2/results/summary_pilot/REPORT.md) references with identical counts, splits, seeds and readout |
| dino_coarse | DINO with parent prediction alone |
| dino_joint | DINO predicts both target families, no KSub |
| ksub_joint | Pooled KSub predicts both target families without concatenating DINO |
| concat_coarse | Equal concatenation with parent prediction alone |
| tree_only | Concatenation and parent prediction with only DINO-predicted tree votes |
| prototype_only | Concatenation and parent prediction with only prototype votes |
| random_width | Concatenation and parent prediction with a seeded Gaussian projection of the concatenation, clipped at zero, normalized and matched to joint fine width |
| pooled_joint | Original joint head, tree votes from DINO and prototype plus parent votes from concatenation |
| conditional | Joint with signed fine predictions of targets centered within training parent |
| shuffled | Joint with both target families permuted together within training parent |

The last three controls rerun the pooled pilot for comparison with the saved per-image results. Here conditional and shuffled always use pooled KSub. The iteration 2 full test arms with those names use Ward-trained KSub. The single-branch ablations hold the fine block weight fixed while changing its dimension. The random-width control tests dimension and random projection together. It does not match the covariance of learned scores.

## Endpoints

The primary representation endpoint is mAP against training images in the query parent. The primary discovery endpoint is Hungarian accuracy on validation predictions from training centroids, using ten k-means initializations per parent and the shared estimated K. Coverage averages the fraction of subclasses achieving at least half recovery. Inspect both distance ratios, within-subclass variance and effective rank for loss of diversity. R5 and oracle-K diagnostics are outside these validation ablations. Agreement checks compare per-query hits and AP to the earlier pilot, with raw cluster index agreement reported separately.

## Reproduction

From the repository root with the original caches and iteration 2 artifacts in place, run in a separate copy to avoid replacing existing results.

```bash
dir=codex_sprint/iteration3
sbatch "$dir/check.sh"
array=$(sbatch --parsable "$dir/run.sh")
sbatch --dependency=afterok:$array "$dir/report.sh"
```

[Config](configs/ablation.yaml) fixes group order and the six iteration 2 task indices per group. Slurm IDs 0–5 are single-input arms, 6–11 are block controls and 12–17 are joint controls. The scripts use the repository diffusion environment. Each task records scores, assignments, maps, centroids, dimensionality and hashes in results/DATASET/sSEED/GROUP. The report verifies inputs against the earlier pilot, recalculates mean hits and AP from per-image records and checks equal counts before aggregation. Results are exploratory because Cars and CIFAR validation have been used for earlier design choices.

## Run record · 22 December 2026

Slurm array 531244 (18 tasks), checks 531287 and aggregate 531276 all exited 0. Joblib emitted worker-stop warnings in CIFAR-100 tasks 7, 9, 11, 13, 15 and 17. All expected outputs passed verification. Both synthetic tests passed. Each new validation prediction was checked against its saved centroids. All 18 reruns reproduced the original per-image assignments and AP exactly. The summary contains 78 method-seed rows, including 18 cached reference rows.

See [results](results/REPORT.md), [class measurements](results/classes.csv), [seed means](results/seeds.csv), [aggregate](results/summary.csv), [paired bootstrap](results/paired.csv) and [replay](results/replay.csv). The [research index](../LATEST.md) highlights the conclusions. No external baseline or new test-set experiment was submitted.
