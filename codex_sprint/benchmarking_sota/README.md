# Phase B · frozen DINOv3-L comparisons

The protocol follows iteration 3 held-out evaluation on Cars (maskcon_new), CIFAR-100, Living-17 and Entity-30 with seeds 0–2. The test sets have already been examined in previous work. Treat these comparisons as exploratory. The original split loader applies each dataset's exclusions, including conflicting images. Only training data and coarse labels enter fitting. Test parents restrict retrieval and discovery. Hidden labels enter the sprint scoring functions only.

## Comparison plan

1. Check discovery on held-back training examples and all four heads on synthetic data. Freeze the [recipe](configs/phase_b.yaml).
2. Run the two arrays independently. Each block of 12 tasks follows iteration 2 dataset order within seed, in the method order in the YAML. Each task has its own output under results/DATASET/sSEED/METHOD. Existing scripts and sprint inputs are imported read-only.
3. Verify per-query results and compare with iteration 2 pooled Joint, pooled concatenation, Ward Joint and DINO. Use within-parent train-gallery mAP for representation and Hungarian accuracy for discovery. Report both seed SD and paired 95% parent bootstrap intervals after averaging seeds. Differences are pooled Joint minus comparator, so negative K error differences favor Joint. These are unadjusted intervals.
4. Interpret the matched feature comparison separately from published image training. No end-to-end reproduction or new tuning on test is included.

## What is compared

The learned heads use 50 epochs, two dropout views of frozen features, a 2048-hidden-unit MLP and a normalized 128-dimensional representation. The suffix _ward denotes ten-start training k-means using the same training-derived Ward counts as the sprint. The suffix _own denotes method-specific assignments. The latter can use count priors as detailed below.

* [BuCSFR](https://github.com/BeCarefulOfYournaoke/BuCSFR) follows the released main.py, utils/utils.py and moco/builder.py. After ten warmup epochs, refresh teacher clusters per parent each epoch. Merge disjoint pairs ordered by the smaller group's coding length divided by mutual information. The adaptation permits multiple disjoint merges in each parent per round. The [released image model](original_bucsfr/README.md) stops after one accepted merge per parent per round. Carry the remaining count into the next k-means fit. Use the resulting prototypes for stochastic positive and negative masks, soft contrastive targets and equal coarse CE weighting. Save the count trajectory and final training assignments. The own readout uses nearest last-refresh prototypes with the final teacher. The Ward readout uses the student. Differences include sklearn k-means, frozen views, optimizer, queue and training length. The published initialization uses 125 per Cars parent and 25 per CIFAR parent, with thresholds 1.1 and 2.0. Transfer the CIFAR settings to both BREEDS sets. The release recommends sizing initial partitions using expected fine counts. Report this prior even though no true counts are read. The prior work already builds a hierarchy. Hierarchy construction alone cannot support a novelty claim.
* [FALCON](https://proceedings.mlr.press/v235/grcic24a.html) uses the repository Falcon loss, EMA and Hungarian solver with total width equal to the sum of Ward estimates. The own prediction masks logits by the learned parent mapping. It depends on an estimated total.
* MaskCon imports the existing queue and EMA objective. [Grafit](https://openaccess.thecvf.com/content/ICCV2021/papers/Touvron_Grafit_Learning_Fine-Grained_Image_Representations_With_Coarse_Labels_ICCV_2021_paper.pdf) combines leave-self-out neighborhood probability over a training memory with a one-direction prediction loss against an EMA teacher.
* GEORGE uses the vendored stage-two UMAP and silhouette GMM on DINO with transformed queries. Search K from 2 through 125 on Cars or 20 elsewhere, limited by training size. This omits ERM and group DRO. DeepDPM uses scripts/run_deepdpm.py and the installed external code on 16 train PCA dimensions per parent. Its K is occupied train components.
* Leiden uses the repository self-scaled 15-neighbor graph and modularity. sklearn HDBSCAN uses minimum size 10 and five samples. Both transfer by closest assigned training neighbor. HDBSCAN excludes noise from transfer and falls back to one group if all points are noise. Noise counts are recorded. Discovery-only methods use raw DINO geometry and leave summary mAP blank.

## Slurm record

| Job | Purpose |
|---|---|
| 531603 | CPU integration check, all four passed |
| 531605 | GPU smoke test |
| 531613 | 48 discovery tasks, up to four concurrent |
| 531614 | 48 head tasks, up to three concurrent after GPU check succeeds |
| 531616 | Report after both arrays succeed |

Run from the repository root in a fresh output directory for reproduction. Logs live in logs/. The report writes classes.csv, seeds.csv, summary.csv and paired.csv under results/.

```bash
dir=codex_sprint/benchmarking_sota
mkdir -p "$dir/logs"
cpu=$(sbatch --parsable "$dir/check.sh")
gpu=$(sbatch --parsable "$dir/smoke.sh")
discovery=$(sbatch --parsable --dependency=afterok:$cpu "$dir/discovery.sh")
heads=$(sbatch --parsable --dependency=afterok:$gpu "$dir/heads.sh")
sbatch --dependency=afterok:$discovery:$heads "$dir/report.sh"
```

### Recovery on 22 December 2026

Both initial checks passed. GEORGE tasks 1 and 7 failed in the first array. Retry 531898 used a job-local Numba cache after a stale shared cache handle on CIFAR-100. For the Entity-30 covariance failure, repeat the same GMM search on float64 coordinates only on that specific exception. No changes to seeds, K range, split or model selection. Report 531616 was reconnected to the retry array and the last Grafit task after verifying the other outputs.

After the verification job completes, run `python codex_sprint/benchmarking_sota/render_results.py` from the repository root in the diffusion environment to render [the comparison tables](RESULTS.md). The summary averages parents equally for each seed. The seed SD and the paired bootstrap intervals measure distinct sources of variability.

## R1–R5 follow-up

The [dataset tables](R1_R5.md), [workbook](R1_R5.xlsx) and [per-seed rows](R1_R5_seeds.csv) cover the same R1–R5 subset as iteration 2. Array 531909 and replacement tasks 5–9 in 531930 used the saved Phase B checkpoints and the original iteration 2 evaluator without retraining. The additional metrics are oracle-K test clustering accuracy and stability. The original Ward accuracy and training-gallery mAP are separate endpoints. The archived results are contextual and use the iteration 2 source list. The tables exclude probe and silhouette sweeps.

The comparison addresses the eight requested methods at the level of frozen representations and clustering. It does not cover every published method or establish how the original image-based recipes would rank. The learned heads use dropout on cached features, fewer output dimensions than the Joint representation, and a different training budget. R5 only varies clustering fits. It does not test the stability of a discovered number of clusters.
