# BREEDS benchmark: data

Third benchmark, next to Stanford Cars (docs/DATA.md) and CIFAR-100 (docs/DATA_CIFAR100.md), with the same pipeline. Two subsets, each with its
own data config that plays the role of `configs/data.yaml`: `configs/data_breeds_living17.yaml` and `configs/data_breeds_entity30.yaml`. Any
config that sets `data_config: configs/data_breeds_<subset>.yaml` and `labels: breeds_<subset>` runs on that subset. Plan and experiments:
docs/EXPERIMENT_BREEDS.md.

## Labels
- Coarse = BREEDS superclass (`make_id`, in BREEDS' label order); hidden subclass = ImageNet ILSVRC-2012 class (`fine_id` = `class_id`,
  0..N-1 in ImageNet label order; `imagenet_label` and `wnid` keep the original ids).
  - Living-17: 17 superclasses x 4 classes (K_c = 4).
  - Entity-30: 30 x 8 (K_c = 8).
- The class lists are those of the official benchmarks (Santurkar et al., ICLR 2021): `robustness.tools.breeds_helpers.make_<subset>(info_dir,
  split="rand")`, with source and target subclasses taken together. Every subclass is in every split: BREEDS' source / target split is a
  distribution-shift protocol, which is not our task. The `domain` column of the hierarchy records it.
- `lsgen/data/breeds.py` re-implements the selection, so that no third-party code is run. It covers the longest-path levels, the class search
  that stops at classes, and one `RandomState(2)` drawing from each superclass's sorted pool, duplicates included. Its input is the official
  hierarchy files in `data/breeds/`, copied from MadryLab/BREEDS-Benchmarks `imagenet_class_hierarchy/modified` at commit `f83be50`:
  - `dataset_class_info.json` be90503d…
  - `class_hierarchy.txt` 039cfadd…
  - `node_names.txt` 322af457…
- The superclass names and their order match the paper's tables (`tests/test_breeds.py`). The class lists, with their source / target tags, equal the paper's appendix tables (Living-17 68 / 68, Entity-30 240 / 240; checked 17 Dec 2026
  against a text extraction of the tables). They have not been compared against a run of the official code; in its `breeds_helpers.py`, `split=None`
  (FALCON, ANCOR, SCGM) and `split="rand"` make the same seeded draw, so they select the same subclasses. The original reference is `pip install robustness`, then `make_living17(info_dir, split="rand")`; the union of the two
  returned lists should equal `data/breeds_living17/hierarchy.csv`.
- `data/breeds_<subset>/hierarchy.csv` has the Stanford Cars hierarchy columns (`make` = superclass name, `make_model` = class name), so
  `load_labels` and `coarse_classes` read it unchanged.

## Raw data (read-only)
`raw_root = /nvme/h/eioannou/data_p315/ImageNet/raw/` is the Hugging Face mirror `ILSVRC/imagenet-1k` (gated: accept the terms on the
dataset page, then `hf auth login`). It holds the original JPEG bytes and the standard 0-999 label, with file names that carry the wnid.
image-net.org was unreachable on 8 Dec 2026. `--include` takes a single pattern, so download in two calls:

    cd /nvme/h/eioannou/data_p315/ImageNet/raw
    hf download ILSVRC/imagenet-1k --repo-type dataset --include "data/validation-*" --local-dir .   # 14 shards, 6.3 GB
    hf download ILSVRC/imagenet-1k --repo-type dataset --include "data/train-*" --local-dir .        # 294 shards, ~147 GB
    hf download ILSVRC/imagenet-1k --repo-type dataset classes.py README.md --local-dir .
    chmod -R a-w /nvme/h/eioannou/data_p315/ImageNet/raw

Checks on every run:
- the shard counts (294 / 14);
- the label order of the mirror's `classes.py` against BREEDS' `dataset_class_info.json`;
- that each file name carries its label's wnid;
- 50 test images per class.

The SHA256 of every shard and of the three hierarchy files is stored in `data/breeds_<subset>/manifests/raw_manifest.json`; its `manifest_hash`
is the dataset manifest hash recorded in outputs.

## Images
Each image of a subset's classes is resized so its short side is 256 (bilinear), then the centre 224 x 224 is cropped (the standard ImageNet
evaluation crop). It is stored as a lossless PNG at `derived_root/center_224/{id}.png`. Ids are the ImageNet file stems: `n01440764_10026`
(train) and `ILSVRC2012_val_00000001` (val). Configs refer to the images as crop `center`, size 224; each encoder resizes to its own input
size. 300 random images are re-cropped from their shards on every run and must match byte for byte and pixel for pixel.

`derived_root = /nvme/h/eioannou/data_p315/BREEDS/<subset>/lsgen_derived/` (per subset; classes shared by the two subsets are stored twice) holds:
`center_224/`, `raw_index.parquet`, `metadata.parquet`, `png_shas.json`, `duplicates/sscd_embeddings.npy`, and later `features/`.

## Splits (`data/breeds_<subset>/splits/*.txt`)
| Split | Definition |
|---|---|
| train | ImageNet train minus val (`official_split` = train) |
| val | 10% of ImageNet train, `StratifiedShuffleSplit` by class, seed 0 |
| test | ImageNet val, 50 per class (`official_split` = test); never used for tuning or model selection |
| test_A / test_B | stratified halves of test, seed 0 |

`load_split(..., labels="breeds_<subset>")` drops the conflicting images listed below.

## Conflicting images
These follow CIFAR-100 and the `maskcon_new` scheme on Stanford Cars:
- Every pair of the subset's images, in any splits, is compared. A pair matches if the crops are pixel-identical, or if their SSCD disc_mixup
  cosine is >= 0.75 (short side resized to 288). 0.75 is the Stanford Cars / CIFAR-100 value, fixed before any BREEDS result.
- Images in a matching pair with a **different class** go to `data/breeds_<subset>/splits/exclude.txt` and are excluded from every experiment.
- Same-class pairs are marked (`near_duplicate`), not removed.
- All pairs with cosine >= 0.65 are kept in `data/breeds_<subset>/duplicates_all.csv`.
- `reports/breeds_<subset>/data_summary.md` gives the per-band audit with sampled pairs, to check the threshold. The pair grids show dataset
  images and are not committed.

### Counts (jobs 497035 / 497038, 8 Dec 2026; dataset manifest `80a680a51b0df11e`)
| Subset | train | val | test | excluded (train / val / test) | used (train / val / test) |
|---|---|---|---|---|---|
| Living-17 | 79,560 | 8,840 | 3,400 | 1,215 (1,032 / 106 / 77) | 78,528 / 8,734 / 3,323 |
| Entity-30 | 277,045 | 30,783 | 12,000 | 1,312 (1,064 / 125 / 123) | 275,981 / 30,658 / 11,877 |

- Living-17 has 1,300 train images per class. Entity-30 has 738 to 1,300.
- Most conflicts are known ImageNet cross-class copies: pixel-identical pairs with different classes number 429 (Living-17) and 563 (Entity-30).
  They are mostly sibling classes. On Living-17 the largest are common newt / eft (60 pairs at >= 0.75), red fox / kit fox (53), and garden
  spider / black and gold garden spider (49), then the wolves.
- Threshold check on the sampled pair grids: in [0.75, 0.8) every different-class pair is the same photo, so 0.75 removes no distinct images.
  In [0.70, 0.75) most different-class pairs are also the same photo, so 0.75 misses a few. Between 0.65 and 0.75 there are 55 different-class
  pairs on Living-17 and 37 on Entity-30, at most 0.1% of the images. These are kept: 0.75 was fixed before the run and is the value used on
  the other benchmarks.
- PNGs hold the decoded pixels only. ICC profiles are dropped, and colours are not converted, as in torchvision's ImageNet loading.

## Run
`sbatch slurm/prepare_breeds.sh` for Living-17; `CONFIG=configs/data_breeds_entity30.yaml sbatch slurm/prepare_breeds.sh` for Entity-30. The
stages are raw, splits, duplicates, finalize and report; SSCD needs the GPU. Only `raw` is BREEDS-specific; the other stages are those of
`scripts/prepare_cifar100.py`.
