# Latent subclass discovery · 22 December 2026

**Current result** — Predicting the joint pseudo-label targets improves within-parent retrieval over simple DINO + KSub concatenation on four test sets. The evidence for improving assignment accuracy over concatenation is weaker. We have no uniform winner between pooled and Ward training counts.

## Phase 3A · held-out evaluation complete

[Full test tables](iteration3/test_results/REPORT.md) · [Frozen protocol](iteration3/TEST_PROTOCOL.md) · [Per-seed results](iteration3/test_results/seeds.csv) · [Paired intervals](iteration3/test_results/paired.csv) · [Replay checks](iteration3/test_results/replay.csv)

Conditional with **pooled** KSub had the highest four-dataset mean ACC (88.254%) and mAP (86.332%). Tree-only averaged 88.214% ACC and led on CIFAR-100, Living-17 and Entity-30. Prototype-only led on Cars. The small mean advantage does not establish a universal winner. The iteration 2 conditional test arm used a different, Ward-trained encoder.

All 36 tasks completed after retrying array 531339 indices 22–25 under 531609 for node failures. The first reporting attempt 531341 expected method and seed columns in the individual image files. Corrected report job 531888 verified them against the run metadata and scores and completed successfully. All 12 Joint pooled replays matched assignments and per-image AP exactly. The report contains 120 fresh method-seed evaluations and 36 matched cached references. From the repository root, submit `sbatch codex_sprint/iteration3/test.sh`, then `sbatch codex_sprint/iteration3/test_report.sh` after completion. Rerunning replaces outputs.

## Phase 3A · earlier validation results

All 18 Slurm array tasks (531244), two synthetic tests (531287) and the summary job (531276) completed successfully. See [protocol and reproduction](iteration3/README.md), [results and intervals](iteration3/results/REPORT.md), [per-seed results](iteration3/results/seeds.csv) and [replay checks](iteration3/results/replay.csv). These are 60 fresh method-seed evaluations including 18 reruns, plus 18 cached reference records. All use training-derived Ward counts. No test scores were added.

Joint pooled improved retrieval over the width-matched random control by 1.09 points on Cars and 2.38 on CIFAR-100. It beat each single-input pipeline on retrieval. Its ACC gains over simple concatenation remain uncertain on both datasets. Prototype-only had the best Cars ACC and mAP (85.19% and 85.20%). Tree-only had the best CIFAR-100 ACC (92.54%) and conditional pooled had the best CIFAR-100 mAP (88.34%). Do not select branches per dataset from these results. The conditional and shuffled controls in this phase use pooled KSub, unlike the Ward-trained test results below.

## Iterations 1 and 2 · results index

| Question | Record |
|---|---|
| What was fixed before testing? | [Protocol](iteration2/PROTOCOL.md) and [dataset recipes](iteration2/configs/) |
| What happened after 100 epochs? | [Iteration 2](iteration2/REPORT.md) and [complete unknown-K test results](iteration2/results/summary_test/REPORT.md) |
| What did the archived baselines achieve? | [R1–R5 and shared-dataset tables](iteration2/results/summary_test/R1_R5.md) and [per-seed source paths](iteration2/results/summary_test/r15_seeds.csv) |
| How uncertain are the estimates? | [Prespecified and control contrasts](iteration2/results/summary_test/paired.csv) and [additional Conditional contrasts](iteration2/results/summary_test/r15_paired.csv) |
| How good are the counts? | [Per-class estimates](iteration2/results/counts.csv) and [aggregate](iteration2/results/count_summary.csv) |
| What happened on validation? | [Full](iteration2/results/summary_val/REPORT.md), [cached head](iteration2/results/summary_pilot/REPORT.md), [tree scale](iteration2/results/summary_scale/REPORT.md), [short training](iteration2/results/summary_short/REPORT.md) |
| What was tried initially? | [Frozen iteration 1 record](ITERATION_1.md). The root README, REPORT and METHOD files are iteration 1 archives covered by the original checksum list. |

The refreshed comparison covers 108 sprint method-seed records and 126 archived records. Unavailable entries remain blank or dashed. These are local implementations with varying encoder sizes and seed counts. FALCON and SCGM used total fine counts and GEORGE used count-informed bounds. Entity-30 lacks most external comparisons. The archived oracle accuracy table cannot establish superiority for automatic K discovery.

Two earlier chat transcriptions are superseded by the generated R2 oracle table. Entity-30 pooled KSub scored **90.518%** and Living-17 LeJEPA + KSub scored **85.332%**. The underlying run files were unchanged.

## Research plan · first step complete

1. **Isolate the representation effect (completed in phase 3A).** On Cars and CIFAR-100 validation, hold DINOv3-L, parent labels, splits, seeds, training-derived K and final clustering fixed. Compare Joint pooled to pooled concatenation, a DINO-only version predicting both target families, DINO plus coarse prediction only, and a shuffled control on the same pooled head. Match the budget for output dimensions and normalization. Keep Joint Ward versus Conditional as a separate matched pair. Reuse existing controls where identical.
2. **Benchmark the closest alternatives.** Prioritize [BuCSFR](https://openaccess.thecvf.com/content/ICCV2025/papers/Shi_Learning_Separable_Fine-Grained_Representation_via_Dendrogram_Construction_from_Coarse_Labels_ICCV_2025_paper.pdf), a coarse-label method that builds a hierarchy without specifying the class count. Add matched MaskCon and an explicitly labeled [FALCON](https://proceedings.mlr.press/v235/grcic24a.html) adaptation using the sum of training-estimated counts. Report frozen-head adaptations separately from original training protocols. Extend to Entity-30 once the implementations are verified.
3. **Test robustness.** Compare Ward, pooled and a graph-based count estimator under imbalanced training sizes and on an untouched hierarchy. Hold embeddings fixed for count comparisons. Use natural frequency shifts or a separately constructed evaluation set and keep fine labels outside training. Report rare-subclass recovery, K error, coverage, participation ratio and within-subclass variance.
4. **Decide the claim before further tests.** For representation, prioritize within-parent train-gallery mAP. For discovery, prioritize unknown-K Hungarian ACC. Include paired class intervals, seed variability and the R1–R5 diagnostics. If retrieval improves alone, limit the claim to retrieval. The four test splits have already been inspected. Use new held-out data for confirmatory claims after further method choices.

No additional baseline training was submitted for this update.
