# BuCSFR image training on the sprint splits

This is a separate benchmark from the earlier [frozen-feature adaptation](../README.md). That adaptation changes the encoder, views, queue and schedule, and accepts multiple disjoint merges in one round. The official run_hkmeans stops after one accepted merge per parent per epoch. Keep those results distinct.

## Model and provenance

The [authors' repository](https://github.com/BeCarefulOfYournaoke/BuCSFR/tree/8f4da24806ed30662ab9be33e377d9b32b5f2cd9) and its releases did not provide trained BuCSFR checkpoints when checked. Their ResNet-50 implementation initializes both encoders via torchvision pretrained=True. We load the same [ImageNet-1K V1 state](https://download.pytorch.org/models/resnet50-0676ba61.pth) locally, verify its full SHA-256, then train with the [released Cars and CIFAR commands](https://github.com/BeCarefulOfYournaoke/BuCSFR/blob/8f4da24806ed30662ab9be33e377d9b32b5f2cd9/train.sh). These runs do not use the separately mentioned MoCo-v3 ViT initializer.

[train.py](train.py) calls unmodified upstream MoCo, augmentations and run_hkmeans. The wrapper supplies sprint splits, two-process DDP, synchronous cluster broadcasts, checkpointing and the release's equal-weight loss and cosine SGD schedule. An unexpected fallback in the upstream contrastive sampling code fails the job. The data loader returns only views, row indices and coarse labels. Our preflight checked the authors' Cars mapping against all 196 project classes. Stanford Cars uses full original photographs and the weak then strong augmentation pair. CIFAR-100 uses the native images and the two-crop augmentation. Code and data reside in the project environment, with newer Torch, torchvision and FAISS than the original environment. The two GPU ranks use a global batch of 256. At each refresh rank zero extracts momentum projections and builds the hierarchy. The second rank receives its tensors. The hierarchy uses 128-dimensional projections. The representation for retrieval is the raw **2048-dimensional query ResNet-50 output** from extract_embedding_q.

These are method reproductions under the sprint protocol. We retain the official exclusions, training/validation separation and original test IDs. We skip the authors' epoch-by-epoch test monitoring and use only the last epoch. Cars and CIFAR-100 start at 125 and 25 clusters per parent with thresholds 1.1 and 2.0. These dataset-specific budgets reflect prior knowledge. Living-17 and Entity-30 have no released recipes and are transfers using prepared center images, CIFAR's 25 and 2.0, and the same two-view transformations. The ImageNet-supervised initialization overlaps the BREEDS fine taxonomy and may have seen underlying images, so results there cannot support a claim of no prior fine supervision. The DINOv3-L and ResNet-50 systems also differ in model size, initial training and input processing.

## Outputs and interpretation

Each run writes a checkpoint, stage manifests, train.npz and test.npz with ordered IDs and unnormalized features under runs/DATASET/sSEED. [Scoring](score_bucsfr.py) normalizes these features and checks IDs. It uses iteration 2's training Ward counts and ten-start spherical readout for both systems. ACC measures that shared readout, not the native hierarchy. The latter's count trajectory is stored in the checkpoint. The report includes within-parent train-gallery mAP, R1–R5 diagnostics, and global test-to-test retrieval with self excluded and without a parent restriction. Global retrieval follows the authors' cosine ranking, using explicit self exclusion. It is averaged over queries. The other metrics average parents equally. Test oracle K enters only R2 and R5 diagnostics. The earlier pooled Joint maps are applied to the same test images and checked against the saved assignments. [Summary](summarize.py) produces dataset-level files and RESULTS.md with 10,000 paired parent bootstrap draws after averaging seeds. Intervals are unadjusted. This is exploratory since these test sets were already inspected.

## Reproduction

From the repository root in the diffusion environment, prepare ignored local dependencies if missing.

```bash
dir=codex_sprint/benchmarking_sota/original_bucsfr
git clone https://github.com/BeCarefulOfYournaoke/BuCSFR.git "$dir/upstream"
git -C "$dir/upstream" checkout 8f4da24806ed30662ab9be33e377d9b32b5f2cd9
python -m pip install --no-deps --target "$dir/deps" faiss-gpu-cu12==1.14.1.post1 icecream==2.3.1 colorama==0.4.6
curl -fsSL -o "$dir/resnet50-0676ba61.pth" https://download.pytorch.org/models/resnet50-0676ba61.pth
sbatch "$dir/check.sh"
sbatch "$dir/smoke.sh"
```

Once both checks pass, run `bash "$dir/submit.sh"` in a fresh output directory. Task order follows iteration 2, four datasets per seed. Stage arrays divide 100 epochs into one job for Cars and CIFAR-100, two for Living-17 and five for Entity-30. This accommodates the cluster time limit. Counts, queue, model and optimizer persist across stages. Worker random streams can differ from uninterrupted training. Each successor waits for the corresponding predecessor. The report waits for every evaluation. Use logs/submissions-* for scheduler IDs.

## Submission record · 22 December 2026

Reference job 532122 reproduced the 12 saved Joint query assignments. Initial smoke job 532124 caught a mismatched integer broadcast buffer. Corrected smoke job 532125 exited successfully after a warm-up step, real hierarchy update, hierarchy-aware step and query-encoder extraction on 512 training images. The smoke artifact is excluded from all scoring.

| Stage | Training array | Evaluation after final stage |
|---|---|---|
| 0 | 532133 | 532134 for Cars and CIFAR-100 |
| 1 | 532135 | 532136 for Living-17 |
| 2 | 532137 | |
| 3 | 532138 | |
| 4 | 532139 | 532140 for Entity-30 |

Report 532141 depends on all three evaluation arrays. This records submission only.

## Living-17 resumed · 29 December 2026

Stage 1 of Living-17 (532135, tasks 2, 6, 10) aborted in epoch 87 on all three seeds: when a stage starts after the warm-up, the data-loading workers are forked after the first faiss GPU clustering and inherit its objects, and a worker that garbage-collects one aborts. `train.py` now calls `gc.collect()` after each clustering, before the fork. This does not change the training computation. The runs resume from their epoch-85 checkpoints. The stuck jobs 532136 and 532141 were cancelled and resubmitted.

All three seeds then completed 100 epochs (557751) and were scored (557752, seeds 0-2; conflicting images excluded): see RESULTS.md and `../comparison/`. Full R1-R5: `codex_sprint/iteration3/test_results/R1_R5.md`.
