# Part-correspondence re-ranking (frozen DINOv3-L patch tokens)

Motivation. Frozen DINOv3 already holds the subclass: fine probe 0.95, same-class top-5 neighbours share the subclass about 90% of the time. But
oracle-K clustering ACC is 0.80 (docs/EXPERIMENT_CLUSTERING.md). Orderless statistics of the patch tokens did not help: Gram features gave
-0.01 on the fine probe (`reports/gram_check`), and patch-mean pooling lost to CLS (docs/EXPERIMENT_CSPEC.md). What is still unused is *where*
the parts are. Two cars of one model share parts (badge, grille, lights, cab length) at consistent positions. The test: re-score each image's
frozen-DINO neighbours by patch matches that agree on one geometric transform (spatial verification, as in instance retrieval: Philbin et al.
2007). Does that fix wrongly linked siblings? Expected limits, stated in advance:
- The score cannot link a front view with a rear view, because they share no parts.
- It may reward the same viewpoint more than the same model.
- Year variants may look identical, and a badge match may pull towards the make.
- CIFAR-100 (32 px) has hardly any parts, so it is not run.

Training-free, coarse labels only (candidates within the coarse class). Fine labels, make and model names are used only to score
(`lsgen/eval/rerank.py`). Stanford Cars `maskcon_new`, **train** split, as the identity check: no parameter is fit, and val is too small
(about 4 images per subclass). Conflicting images excluded (`load_split`, `exclude_maskcon_new.txt`: 7,231 train images).

## Method (`lsgen/methods/patchmatch.py`)
1. Candidates: each image's K = 30 nearest images of its body type by frozen DINOv3-L CLS cosine (`dinov3_large_256`).
2. Patch tokens of DINOv3-L, L2-normalised, from the stored 256 px bbox15 crops resized to the input size. CLS and register tokens are dropped.
   Only patches whose centre lies inside the car's bounding box are used.
3. `match`: mutual nearest-neighbour patch pairs. Score = summed cosine / sqrt(n_a n_b), where n is the number of car patches.
4. `verified`: the same, over only the mutual matches that fit one 2D similarity transform q = a p + c. a is a complex scale and rotation,
   limited to scale in [2/3, 3/2] and rotation <= 20 degrees, since the crops are normalised to the bbox. The mirrored transform
   q = a (-conj p) + c is tried too, so left- and right-facing cars can match without re-embedding mirror images. RANSAC: 128 hypotheses from
   2 random matches, inlier tolerance 0.05 of the crop side.
5. Fusion: `fused_*` = Borda count of the DINO rank and the patch-score rank (ties to DINO). This is parameter-free. The patch score
   re-orders DINO's list; it does not replace it.

All settings are fixed in advance and not tuned. Primary arm: 448 px input (28 x 28 patches of 16 px; the badge spans a few patches).
Secondary arm: 224 px (14 x 14, the resolution of the cached CLS).

## Measurements (macro over the 8 body types, 95% CI from resampling anchor images, `n_boot` 200)
- **(1) Diagnostic of DINO's errors (`errors.csv`).** Over DINO's wrong top-5 neighbours, the share of each kind: other year of the same model
  (`wrong_year`), other model of the same make (`wrong_same_make`), other make (`wrong_other_make`); each also restricted to the same view
  (`*_same_view`). Also: the candidate recall (the share of each image's same-subclass images that are among its 30 candidates), the p@5
  ceiling of a perfect re-ranking, and the share of cross-view pairs among the same-subclass images found and among those missed.
  View proxy: the facing direction from the flip-consistency of the CLS (`flip_proxies`, docs/EXPERIMENT_NHP.md). It separates left- from
  right-facing cars, **not front from rear**. That is a known limit: no front/rear proxy exists without new labels.
- **(2) Re-ranking (`rerank.csv`).** p@5 and AUROC over the candidate pairs, for `dino`, `match`, `verified`, `fused_match` and `fused_verified`.
  Separate AUROCs of same-subclass pairs against each sibling kind (`auroc_year_*`, `auroc_same_make_*`, `auroc_other_make_*`) and within
  same-view and cross-view pairs. `gain_p5` = fused_verified - dino; `gain_p5_layout` = fused_verified - fused_match.
- **(3) Clustering (`clustering.csv`).** Diffusion maps (as docs/EXPERIMENT_CLUSTERING.md, t = 1, k-means 10 inits, seeds 0-2) with oracle K
  on the graph that links each image to its 15 best candidates, under `dino`, `fused_match` or `fused_verified`. Edge weights come from the DINO
  distances in all three, so only the choice of neighbours differs. ACC / NMI / ARI per body type, with no CI (the graph is built on all images).

## Rules, fixed before any result (primary arm; the 224 px arm is reported with the same rules)
- **Diagnostic:** the re-ranking targets enough errors only if `wrong_other_make_same_view` >= 0.25. Otherwise the result is reported as
  "targets too few errors", whatever (2) and (3) show.
- **Re-ranking:** go if `gain_p5` >= 0.02 and its CI lower bound is > 0 (the identity check's rule).
- **Layout:** the "configural" reading holds only if the CI of `gain_p5_layout` lies above 0. If it doesn't, the gain comes from the
  features, not from their positions.
- **Clustering (decisive):** macro ACC oracle K of the `fused_verified` graph >= the `dino` graph + 0.02. Only then does the score go to the
  test split (R2 / R5, with diffusion maps, against frozen DINOv3-L with diffusion maps).

## Code and commands
`lsgen/methods/patchmatch.py` (matching, RANSAC), `lsgen/eval/rerank.py` (metrics), `lsgen/eval/clustering.py` (`neighbour_graph`,
`graph_diffusion_fit`), `scripts/patch_rerank.py`, `tests/test_patchmatch.py`. Patch tokens are cached in
`<derived_root>/patch_tokens/` (448 px train: 11.6 GB) and pair scores in `<derived_root>/patch_rerank/<report_dir>/scores.npz`.
```
CONFIG=configs/patch_rerank_maskcon_new_quick.yaml sbatch slurm/patch_rerank.sh   # smoke test, 60 images per body type
sbatch slurm/patch_rerank.sh                                                       # primary arm, 448 px
CONFIG=configs/patch_rerank_maskcon_new_224.yaml sbatch slurm/patch_rerank.sh     # 224 px arm
```
Output: `reports/patch_rerank_maskcon_new{,_224}/{errors,rerank,clustering}.csv` + summary.json (verdict lines).

## Result (8 Dec 2026; jobs 495379 (448 px), 495380 (224 px); train, conflicting images excluded: 7,231 images): every rule fails, stop
Macro over the 8 body types, 95% CI. Smoke test 495370 (60 images per body type) checked the pipeline only.

| | 448 px (primary) | 224 px |
|---|---|---|
| DINO p@5 (ceiling of a perfect re-ranking of the 30) | 0.913 (0.996) | same |
| p@5 `match` / `verified` (patch score alone) | 0.828 / 0.798 | 0.834 / 0.804 |
| p@5 `fused_match` / `fused_verified` | 0.895 / 0.888 | 0.897 / 0.888 |
| `gain_p5` (rule >= +0.02, lo > 0) | -0.026 [-0.028, -0.023] | -0.025 [-0.028, -0.022] |
| `gain_p5_layout` (rule: CI > 0) | -0.007 [-0.009, -0.005] | -0.009 [-0.011, -0.007] |
| AUROC over candidate pairs: dino / match / verified | 0.660 / 0.533 / 0.489 | 0.660 / 0.541 / 0.499 |
| clustering ACC oracle K: dino / fused_match / fused_verified graph | 0.833 / 0.816 / 0.803 | 0.833 / 0.810 / 0.808 |

- **The diagnostic already says the target is small.** Of DINO's wrong top-5 neighbours, 50% are other models of the same make, 14% other years
  of the same model and 36% other makes; same-view other-make errors are 0.224 (rule >= 0.25). Brand styling, not a missing badge, causes most errors.
- **Among DINO's 30 candidates the patch score is at chance** (verified AUROC 0.49, below DINO's 0.66 on these hard pairs). This holds for every
  sibling kind and in same- and cross-view pairs. The layout check makes it worse (`verified` < `match`). The cars of one body type share their layout,
  so geometric agreement does not separate models. The configural reading does not hold for these features.
- **What limits DINO is recall, not ranking:** only 66% of an image's same-subclass images are among its 30 nearest. Cross-facing pairs are as
  common among the missed (0.51) as among the found (0.49), so left/right facing does not explain the misses. Front/rear is not measured.
- 448 vs 224 px makes no difference. Runtime: 2.5 / 1.4 min per arm (token extraction 1.5 min at 448 px, matching 10 s on one RTX PRO 6000).
