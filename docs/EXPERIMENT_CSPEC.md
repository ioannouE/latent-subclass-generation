# Beyond the frozen CLS token: patch pooling and the coarse-contrastive spectrum

Motivation. Frozen DINOv3 with good clustering matches or beats every trained subclass method so far (ksub, geosub, NHP, SCGM-G).
The subclass is already linearly present in frozen DINOv3-B: a within-make linear probe reaches 0.96 fine accuracy
(`reports/gram_check/probe_fine.csv`). Yet most within-coarse variance is not subclass variance (R4 `var_ratio` about 0.69), and Gate 0 found that
linear nuisance proxies (colour, background, pose) do not explain that variance (docs/EXPERIMENT_NHP.md). So the gap is the **metric** inside a
coarse class, not missing information. Two training-free steps test this. Step 1 changes the feature: patch tokens instead of the CLS token.
Step 2 changes the metric: it uses the other coarse classes as a reference for variation that is not subclass structure. Both use coarse labels
only. Fine labels are used only for scoring (lsgen/eval/). Conflicting images are excluded everywhere (`load_split`).

## Step 1: patch-token pooling (implemented)

Since PLAN.md the embedding has been the CLS token. Make-model identity lives in small parts (grille, lights, badge), and the CLS token
summarises the whole image. Resolution alone moved little: DINOv3-L kNN fine went from 0.910 at 128 px to 0.914 at 256 px (reports/features.md).

- Encoders (`lsgen/features/encoders.py`, `pool_tokens`; same DINOv3-L weights, same 224 px input and the same crops as `dinov3_large`):
  - `dinov3_large_patch`: mean of the 196 patch tokens. The 4 register tokens are never used.
  - `dinov3_large_clspatch`: [CLS / |CLS|, patch mean / |patch mean|] (2048-d). Each part is L2-normalised so that both weigh equally, as in
    DINO's linear evaluation (CLS concatenated with the average patch token).
- Cars: 256 px bbox15 crops only. CIFAR-100: native 32 px. Scored on **val** (fit/reference = train) with two clusterers:
  k-means (all R1-R5 tables), and diffusion maps (R2 / R5, the settings of docs/EXPERIMENT_CLUSTERING.md, fixed there and not tuned).
  Diffusion maps are run because frozen DINOv3-L with diffusion maps is the strongest frozen baseline.
- **Choice rule, fixed before any result, applied to each clusterer separately.** The primary metric is the val R2 ACC with oracle K
  (`r2_oracle.csv`, macro row). A pooling replaces CLS if it beats CLS by >= 0.02 on at least one dataset (Cars maskcon_new, CIFAR-100) and is no
  more than 0.01 worse on the other. If both poolings qualify, the one with the higher mean over the two datasets wins. Otherwise CLS stays. If the
  two clusterers choose differently, the diffusion-map choice wins, since diffusion maps are the baseline to beat. Secondary metrics, reported and
  not used for the choice: R2 ACC with K-hat, R4 `var_ratio`, R5. The chosen feature is the input of step 2. Test is not used here.
- **If a pooling wins (and only then):**
  - Test, 3 seeds where the method has seeds: the chosen feature with k-means and with diffusion maps, against frozen DINOv3-B / L (CLS) with
    k-means and with diffusion maps, ksub final (known K), ksub a2f (unknown K) and SCGM-G, all as already reported. Primary metrics: R2 ACC oracle K
    and ACC own. Secondary: R4 `var_ratio` and R5 ARI boot.
  - Optional: ksub retrained on the chosen feature with the final configuration, unchanged. If it still loses to the frozen chosen feature with
    diffusion maps, that supports the benchmark finding: the representation is not the limit.

```
sbatch slurm/extract_features.sh                                          # Cars (configs/features.yaml); cached encoders are skipped
CONFIG=configs/features_cifar100.yaml sbatch slurm/extract_features.sh
CONFIG=configs/eval_repr_maskcon_new_pool_val.yaml sbatch slurm/eval_representation.sh               # after the extraction jobs
CONFIG=configs/eval_repr_cifar100_pool_val.yaml sbatch slurm/eval_representation.sh
CONFIG=configs/eval_repr_maskcon_new_pool_diffusion_val.yaml sbatch slurm/eval_representation.sh
CONFIG=configs/eval_repr_cifar100_pool_diffusion_val.yaml sbatch slurm/eval_representation.sh
```
Outputs: `reports/repr_maskcon_new_pool_val/`, `reports/repr_maskcon_new_pool_diffusion_val/`, `reports/cifar100/repr_pool_val/`,
`reports/cifar100/repr_pool_diffusion_val/`.

**Result step 1 (jobs 493865-493870, Cars diffusion re-run 494189; val, conflicting images excluded): CLS stays under both clusterers.**
The first Cars diffusion-map job failed because one val class has 15 images, fewer than the 16 points of a 15-NN graph. `knn_graph` now
clamps the neighbour count to n - 1 (tested). Macro val metrics (R2 ACC oracle K is the primary one; the others are reported but not used for the choice):

| dataset | clusterer | feature | ACC oracle K | ACC K-hat | R5 ARI boot | R4 var ratio |
|---|---|---|---|---|---|---|
| Cars maskcon_new | k-means | CLS | **0.810** | 0.686 | 0.772 | 0.421 |
| | | CLS + patch | 0.779 | 0.664 | 0.720 | 0.509 |
| | | patch | 0.461 | 0.227 | 0.385 | 0.730 |
| | diffusion | CLS | **0.770** | 0.277 | 0.695 | |
| | | CLS + patch | 0.734 | 0.202 | 0.624 | |
| | | patch | 0.454 | 0.162 | 0.403 | |
| CIFAR-100 | k-means | CLS | **0.893** | 0.679 | 0.846 | 0.773 |
| | | CLS + patch | 0.882 | 0.742 | 0.852 | 0.752 |
| | | patch | 0.850 | 0.743 | 0.849 | 0.723 |
| | diffusion | CLS | **0.867** | 0.799 | 0.853 | |
| | | CLS + patch | 0.863 | 0.795 | 0.855 | |
| | | patch | 0.846 | 0.759 | 0.852 | |

- No pooling beats CLS on ACC oracle K anywhere. CLS + patch is 0.03-0.04 worse on Cars and level on CIFAR-100. The patch mean alone falls
  apart on Cars (0.46): part identity is lost when the 196 tokens are averaged.
- Secondary only: on CIFAR-100 the poolings raise k-means ACC K-hat (0.74 vs 0.68) and lower var ratio. With diffusion maps this gain
  disappears, so it does not change the choice.
- Step 2 was gated on CLS and on CLS + patch (the closest pooling), see below.

## Step 2: coarse-contrastive spectrum (spec, not implemented)

Idea: variation that every coarse class shows (framing, lighting, generic pose) is not what separates the subclasses of one class. The pooled
within-class covariance of the *other* coarse classes estimates it without naming it, and that is where NHP's explicit nuisance branch failed. The
directions in which class c varies more than classes usually do are its candidate subclass directions. The number of such directions bounds K.
This is contrastive PCA (Abid et al., Nat. Commun. 2018) with the other coarse classes as the background.

**Method** (all on train, coarse labels only; f = the L2-normalised step-1 feature):
1. Per coarse class c: mean mu_c and covariance S_c. Background S_bg(c) = size-weighted mean of S_c' over c' != c (each class centred on its own mean).
2. Whitening W_c = (S_bg(c) + gamma * s * I)^(-1/2), where s = tr(S_bg(c)) / D. As gamma grows W_c tends to a multiple of I, so the method nests the frozen features.
3. V_c = top-m eigenvectors of W_c S_c W_c, with eigenvalues lambda_1 >= lambda_2 >= ... The embedding of any image x of class c (train, val or test,
   by its coarse label) is z = V_c^T W_c (f(x) - mu_c), with m = 50, the PCA-50 used by the K estimators.
4. Clustering of z within class c: k-means as in R2, so frozen rows and these rows differ only in the space.
5. K-hat from the spectrum (`spectral`): draw n_c points from N(0, S_bg(c)), whiten them with W_c and take the top eigenvalue, 20 times. q = the
   95th percentile of these values. K-hat = 1 + #{i : lambda_i > q}, capped at k_max 60. This is a finite-sample null for "no more variance than a typical class".

Only gamma is free: gamma in {inf (= PCA-50 of the frozen class features), 1, 0.1, 0.01}, chosen on val.

**2a. Premise gate (val, fine labels for scoring only, before any K-hat or clustering run).** R4 `var_ratio` of z (macro over classes with
K_c >= 2) against gamma = inf. **Rule, fixed in advance:** continue only if some gamma < inf lowers `var_ratio` by >= 0.05 on at least one dataset.
Otherwise stop and report: in that case the subclass directions are shared across coarse classes and contrasting removes them. The known risk is
on maskcon_new, where a brand's styling spans body types.
Implemented (`lsgen/methods/cspec.py`, `scripts/cspec_gate.py`) on CLS and on CLS + patch mean, the only pooling step 1 can still choose. R4 is
computed on z as it is, not L2-normalised again. The script also writes the top-50 eigenvalues per class (`spectrum.csv`) for inspection.
```
sbatch slurm/cspec_gate.sh     # both datasets; reports/cspec_gate_maskcon_new_val/, reports/cifar100/cspec_gate_val/
```
The log line `best drop vs gamma=inf` per encoder is the gate value.

**Result 2a (job 494201, val, conflicting images excluded): the gate fails, so step 2 stops here.** Macro R4 `var_ratio` of z (lower is better), 95% CI:

| dataset | feature | gamma = inf | 1 | 0.1 | 0.01 | best drop |
|---|---|---|---|---|---|---|
| Cars maskcon_new | CLS | 0.284 [0.262, 0.307] | 0.343 | 0.352 | 0.360 | -0.060 |
| Cars maskcon_new | CLS + patch | 0.356 | 0.353 | 0.356 | 0.365 | 0.003 |
| CIFAR-100 | CLS | 0.642 [0.637, 0.647] | 0.616 | 0.611 [0.606, 0.615] | 0.611 | 0.031 |
| CIFAR-100 | CLS + patch | 0.623 | 0.589 | 0.591 | 0.595 | 0.033 |

- Cars: contrasting makes the space worse in 7 of 8 coarse classes (up to +0.14). The CIs of gamma = inf and gamma = 1 do not overlap. This is
  the risk named in advance: the directions that separate make-models also vary inside the other body types, so whitening by them removes subclass signal.
- CIFAR-100: a small, consistent gain (17 of 20 classes, CIs apart). It stays below the fixed 0.05 threshold.
- The spectrum would not give K either. At gamma <= 0.1 even the 50th eigenvalue is 2.6-6 (median per class), far above the
  finite-sample edge of about 1.3. Classes differ from the pooled background in dozens of directions that are not subclass directions, so a count above
  the null would hit the cap.

**2b. Known K (val).** R2 ACC oracle K for each gamma. **Rule:** the gamma with the highest macro val ACC oracle K. Ties within 0.01 go to the larger
gamma. The result is a gain only if it beats both the frozen full-dimensional row and gamma = inf.

**2c. Unknown K (val).** `spectral` joins the estimators of `compare_k_estimators.py` (docs/EXPERIMENT_KSUB.md, "K estimators"). The existing
`sil_pca50` and `stability` are also applied in the contrastive space. The same choice rule applies: lowest K err, then lower under share, then
higher val ACC own. Expected weakness, stated in advance: a count of excess eigenvalues under-estimates large K (Sedan, K_c 50) if the
subclass means lie in a low-dimensional subspace.

**2d. Test.** Only the chosen gamma (and the estimator from 2c) go to test, against frozen DINOv3-L with k-means and with diffusion maps
(docs/EXPERIMENT_CLUSTERING.md). Primary: R2 ACC oracle K and ACC own. Secondary: R4 `var_ratio`, R5 ARI boot. Both datasets. Diffusion maps on z
are a separate row, because diffusion maps are the strongest frozen baseline.

**Code plan (minimal).** `lsgen/methods/cspec.py` holds the pure functions: background covariance, whitening, projection, spectral K-hat.
`scripts/cspec_features.py` writes z as embedding CSVs into `features/cspec_<feature>_g<gamma>_<size>/` (train/val/test). These embeddings are
per class, so only the within-class tables are meaningful: R2, R4 and R5, not R1 or R3. The configs list `tables: [r2_oracle, r2_khat, r4, r5]`,
so `eval_representation.py` is unchanged. Tests on synthetic data: (i) a shared nuisance direction added to every class is removed, and a
class-specific direction is kept; (ii) the spectral K-hat recovers K on separated Gaussian subclasses and returns 1 when a class is pure background;
(iii) gamma -> inf gives PCA. CPU only, so it runs through `slurm/eval_representation.sh`-style jobs.

**Leakage.** S_bg uses the other classes' train images and their coarse labels only. Fine labels are used only in 2a-2d scoring. Test is used
only in 2d.
