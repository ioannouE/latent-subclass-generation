# Iteration 2 · What the training scale changes

**Updated 22 December 2026 after full training and test evaluation.** All 12 Ward training runs completed 100 epochs. Each of four datasets has three seeds and nine test representations. Full validation covers Cars and CIFAR-100. The original pooled KSub controls use cached heads. No new method was trained during the documentation refresh.

## Official test findings

The [frozen protocol](PROTOCOL.md) specifies unknown K. Each cell below contains Hungarian ACC / retrieval mAP in percent, macro-averaged over coarse classes and then seeds. The estimate used for final clustering is the same Ward count for every representation, including those trained with pooled counts. Only the training count rule differs between the two joint arms by design. Conditional uses the Ward-trained head. All results use the repository exclusions.

| Representation | Cars | CIFAR-100 | Living-17 | Entity-30 |
|---|---:|---:|---:|---:|
| DINOv3-L | 78.95 / 79.63 | 90.19 / 76.64 | 86.19 / 78.43 | 88.89 / 80.80 |
| Joint pooled | 83.29 / 85.20 | 91.31 / 87.77 | 88.27 / 84.07 | 89.46 / 87.55 |
| Concat Ward | 82.63 / 83.86 | 90.75 / 85.65 | 88.55 / 82.86 | 89.73 / 87.17 |
| Joint Ward | 83.16 / 84.82 | 90.69 / 87.38 | 88.60 / 84.21 | 89.95 / 87.73 |
| Conditional | 83.09 / 84.74 | 90.78 / 87.82 | 88.72 / 84.55 | 90.16 / 87.78 |

- **Training counts.** Joint Ward minus Joint pooled ACC changed by −0.13, −0.63, +0.33 and +0.49 percentage points in table order. Only CIFAR-100 and Entity-30 have paired 95% intervals excluding zero, with opposite signs. Living-17 has identical counts and its observed difference cannot be attributed to the count rule.
- **Joint representation.** Against Ward concatenation, Joint Ward gained 0.96, 1.73, 1.35 and 0.57 mAP points. All four paired intervals exclude zero. All four ACC intervals include zero. Joint pooled also improved mAP over pooled concatenation on all four datasets.
- **Conditional variant.** Relative to DINO, coverage at 50% subclass recovery rose on every dataset. Its gain in ACC over DINO is uncertain on CIFAR-100 and Living-17. On Living-17 effective rank fell from 19.10 to 18.18. Diversity preservation remains an open question. Conditional and Joint pooled differ in both training counts and target processing. Use Joint Ward to isolate the conditional change.

See [all test metrics and paired comparisons](results/summary_test/REPORT.md), [seed means and standard deviations](results/summary_test/summary.csv), [full validation](results/summary_val/REPORT.md) and [count audit](results/count_summary.csv).

### Additional representation diagnostics

The later [R1–R5 comparison](results/summary_test/R1_R5.md) includes archived baselines and was added after the frozen study. Oracle R2 and R5 supply true K only for evaluation. They answer different questions from unknown-K test ACC. The report omits linear probes and the silhouette sweep. [Per-run values and source directories](results/summary_test/r15_seeds.csv) distinguish local sprint runs from archived implementations. R5 resamples the clustering fit. It does not measure stability of the K estimator.

## Earlier validation findings

The estimated scale matters for ranking images. In the DINO-only experiment, the predicted tree groups at the inferred mass beat both half-mass and double-mass cuts on within-class retrieval AP in all eight Cars classes and all twenty CIFAR superclasses after averaging three seeds. The final k-means count was identical in all four arms. The cuts vary in dimensionality and number of groups, so this is evidence for the choice of scale, with a possible capacity confound. The permuted arm preserves the estimated cut widths and occupancies.

| Target size | Cars mAP | CIFAR mAP | Cars ACC | CIFAR ACC |
|---|---:|---:|---:|---:|
| Half | 81.51 | 82.92 | 81.24 | 91.08 |
| Estimated | 82.25 | 84.53 | 81.86 | 90.88 |
| Double | 80.89 | 80.25 | 80.49 | 88.36 |
| Permuted within parent | 79.17 | 72.05 | 80.59 | 86.72 |

[Scale intervention and paired intervals](results/summary_scale/REPORT.md). The estimated scale did not maximize assignment accuracy on CIFAR. Distinguish the mass used to construct prediction targets, the number of prototypes used by a2f, and the final cluster count.

## Isolating the new head

The validation pilot uses the original pooled a2f encoder and Ward counts for all readouts. Conditional centering subtracts the mean one-hot target within each training parent before fitting each fine prediction map. It keeps signed predictions and the unmodified coarse block. Shuffling breaks correspondence to images while preserving the joint distribution of the two target families within each parent.

| Model | Cars ACC | CIFAR ACC | Cars mAP | CIFAR mAP |
|---|---:|---:|---:|---:|
| DINO | 81.39 | 90.70 | 80.01 | 76.53 |
| DINO + pooled a2f | 83.63 | 91.86 | 84.04 | 86.20 |
| Iteration 1 joint | 84.88 | 91.90 | 84.99 | 87.90 |
| Conditional | 85.11 | 91.95 | 84.92 | 88.34 |
| Shuffled | 84.33 | 91.73 | 83.58 | 83.86 |

The conditional mAP change was positive in every CIFAR coarse class and negative in every Cars coarse class. Paired class bootstrap intervals for the ACC differences versus joint include zero in both datasets. Keep the original joint arm as the reference. [Detailed controls](results/summary_pilot/REPORT.md).

## Does the estimator improve ksub training?

[Short CPU pilot](results/summary_short/REPORT.md), seed 0 only, 20 epochs with the original warmup and a shortened cosine schedule. All three arms used the same estimated Ward readout. For DINO + a2f concatenation, switching from twice pooled to twice Ward counts moved Cars ACC from 83.33 to 84.33 and CIFAR from 92.14 to 91.48. Blending normalized tree-agreement and prototype pair distributions 50/50 during training gave 81.98 and 90.19. The raw heads alone were weaker under Ward training in both datasets. These observations do not justify switching training counts universally. The full comparison above supersedes this pilot.

## Four-dataset count audit

Mean absolute error, three seeds. The original pooled count columns enter only the control, fallback and post-fit audit. True counts enter the audit only. No fallback occurred.

| Dataset | Pooled | Ward |
|---|---:|---:|
| Cars | .750 | .417 |
| CIFAR-100 | 1.000 | .000 |
| Living-17 | .000 | .000 |
| Entity-30 | .611 | .444 |

[Per-class estimates](results/counts.csv). Living-17 has identical counts and thus no training-count intervention. On Entity-30 the estimate was eight or nine, with 55.6% exact. Equal-size assumptions remain a limitation.

## Execution

See [frozen protocol](PROTOCOL.md), [iteration 1](../ITERATION_1.md) and [config](configs/experiment.yaml). Scripts run from repository root with the diffusion environment. The array index is dataset position plus four times seed. Every run loads official splits with exclusions, trains on train only, and evaluates within the parent. ACC is Hungarian accuracy of test or validation queries assigned to train centroids. AP ranks the training gallery within the query parent. Scores average parents equally, then seeds. Paired intervals resample parents 10,000 times with seeds averaged first. They do not account for exploratory choices.

| Stage | Slurm ID | Dependency |
|---|---:|---|
| Ward count and tree fits | 530567 | None |
| 100-epoch a2f training | 530568 | Corresponding count fit |
| Official test | 530587 | Corresponding training |
| Official test summary | 530611 | All tests |
| Full validation on Cars and CIFAR | 530620 | Corresponding training |
| Full validation summary | 530627 | All validation tasks |
| Cached-head pilot and summary | 530598, 530612 | Counts |
| Scale controls and summary | 530617, 530618 | Counts available |
| CPU training pilot and summary | 530629, 530636 | Counts available |
| Supplementary oracle R2 and R5 | 531034 | 12 completed tasks on saved test maps |
| Documentation refresh | 531202 | Regenerated summaries after correcting the working directory in failed attempt 531200 |
| Synthetic tests and audit | 530607, 530635 | 11 tests passed, saved validation assignments reproduced exactly |

For a fresh run in an isolated copy with the original caches available, use these commands. The submitted arrays already implement these dependencies. Rerunning in place replaces files.

```bash
cd_dir=codex_sprint/iteration2
counts=$(sbatch --parsable "$cd_dir/estimate.sh")
heads=$(sbatch --parsable --dependency=aftercorr:$counts "$cd_dir/train.sh")
tests=$(sbatch --parsable --dependency=aftercorr:$heads "$cd_dir/test.sh")
sbatch --dependency=afterok:$tests "$cd_dir/summary.sh" test
sbatch --dependency=afterok:$tests "$cd_dir/stability_test.sh"
val=$(sbatch --parsable --dependency=aftercorr:$heads "$cd_dir/validate.sh")
sbatch --dependency=afterok:$val "$cd_dir/summary.sh" val
pilot=$(sbatch --parsable --dependency=afterok:$counts "$cd_dir/pilot.sh")
sbatch --dependency=afterok:$pilot "$cd_dir/summary.sh" pilot
sbatch --dependency=afterok:$pilot "$cd_dir/audit.sh"
scale=$(sbatch --parsable --dependency=afterok:$counts "$cd_dir/scale.sh")
sbatch --dependency=afterok:$scale "$cd_dir/summary.sh" scale
short=$(sbatch --parsable --dependency=afterok:$counts "$cd_dir/short.sh")
sbatch --dependency=afterok:$short "$cd_dir/short_summary.sh"
sbatch "$cd_dir/check.sh"
```

After all stages complete, run `sbatch codex_sprint/iteration2/refresh.sh` from the repository root to verify score, tree and checkpoint hashes, check the per-query summaries and rebuild the test, validation, pilot, scale, short and R1–R5 reports. The count audit has its own script above.

Per-seed checkpoints, fitted maps and centroids stay local under `results/<dataset>/s<seed>/`. The [inference module](inference.py) applies the fitted maps to new DINO vectors. Coarse labels are only required for within-parent assignment. No test tuning, generation, commit or push was performed.
