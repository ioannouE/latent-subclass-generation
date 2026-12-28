# Unknown-count subclass discovery on DINOv3-L

All experiments are exploratory validation runs on Cars `maskcon_new` and CIFAR-100. See [the findings](REPORT.md). The Slurm scripts use the existing diffusion environment and the cached artifacts listed in [configs/data.yaml](configs/data.yaml). Use the repository root as the working directory. Scripts write under `codex_sprint`. Rerunning the same configuration replaces its results.

## Reproduction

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

## How the methods fit together

- [forest.py](forest.py) estimates the shared mass and cuts trees. It also fits an inductive ridge head to predict the cut memberships. [mass.py](mass.py) contains the density calculation.
- [partition.py](partition.py) searches for a better allocation of a fixed number of centroids using split and merge moves. The `split` readout uses this search. The `kmeans` readout fits ordinary train k-means with ten initializations and predicts by cosine similarity to normalized centroids.
- [distill.py](distill.py) predicts the repaired assignments. [joint.py](joint.py) combines tree and repaired targets in one embedding. [context.py](context.py) and [geometry.py](geometry.py) implement competing alternatives.
- [matched.py](matched.py) runs matched comparisons. [validate.py](validate.py) runs baselines and pilot experiments. [metrics/eval](metrics/eval) contains scoring, aggregation and plotting. The code reads only train and val feature CSVs, using the repository split loader and label-specific exclusion lists.
- [stability.py](stability.py) and [adaptive.py](adaptive.py) test mass estimation on perturbed training sets. [tail.py](tail.py) repeats the sampling rule in `scripts/compare_k_estimators.py`. [probes.py](probes.py) runs a separate evaluation-only probe with the repository classifier.

## Using the joint representation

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

## Output guide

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

## Verification

The sprint ran against repository revision `cad520f`. The two PNG plots are generated files, ignored by the repository's existing image rule. The summary job recreates both from the saved tables. The audit job writes `by_subclass.csv` in each summary folder and verifies the counts and query-level metrics for the matched k-means controls. All scripts assume the repository's existing data and feature caches. None of the Slurm commands trains or downloads a backbone.

The score columns `ap`, `retrieval`, `loo_match`, `stability` and `failures` are blank for the original pooled baselines because those pilot runs did not write query-level assignments. Compare these columns using the matched-count runs. The sample ID and fine ID columns in the evaluation outputs are dataset metadata, not inputs to the estimators. The files are for local research use.

The checksum list in `ARTIFACTS.sha256` covers sprint code, configs, write-ups and summary files at handoff. Verify it from the repository root with `sha256sum --check codex_sprint/ARTIFACTS.sha256`. Regenerating results or editing the report can change the hashes.
