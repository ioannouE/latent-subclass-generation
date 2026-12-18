# Data protocol (Step 1, Milestone 1)

CIFAR-100 (second benchmark, same pipeline): docs/DATA_CIFAR100.md.

Built by `sbatch slurm/prepare_data.sh` on a GPU node (runs `scripts/prepare_data.py --config configs/data.yaml`,
then `scripts/build_episodes.py --config configs/episodes.yaml`).
The SSCD step of the `duplicates` stage needs a GPU; the other stages use CPU workers.

## Raw data (read-only)
`raw_root = /nvme/h/eioannou/data_p315/Stanford_Cars/kaggle/` (Kaggle mirror `eduardo4jesus/stanford-cars-dataset`).

| Path | Content |
|---|---|
| `car_devkit/` | empty (artefact of the Kaggle mirror) |
| `devkit/cars_meta.mat` | 196 class names |
| `devkit/cars_train_annos.mat` | 8,144 records: bbox, class, fname |
| `devkit/cars_test_annos.mat` | 8,041 records: bbox, fname (no class) |
| `devkit/cars_test_annos_withlabels.mat` | 8,041 records incl. class. Third-party copy from github.com/jhpohovey/StanfordCars-Dataset; sha256 `790f75be…` equals the copy in `Stanford_Cars/torchvision_layout/`. Verified record-by-record (fname + bbox, same order) against the official unlabelled file on every run |
| `cars_train/cars_train/*.jpg`, `cars_test/cars_test/*.jpg` | images, one folder level deeper than the folder name suggests |

Verified on every run: 16,185 images (8,144 / 8,041), 196 classes in each split, one bbox per image, every
annotation points to a readable image, all bboxes within `[1, W] x [1, H]`; 34 greyscale images. SHA256 of every raw
file: `data/manifests/raw_manifest.json` (its `manifest_hash` is the "dataset manifest hash" recorded in outputs).

## Labels
- Coarse = make (49), hidden subclass = **make-model** (189, `fine_id`; decision 7 Oct 2026, earlier results used the 196 official
  make-model-year classes). The official class survives only as `class_id` (split stratification, audit).
- Parsing: `lsgen/data/hierarchy.py`. Makes are the first token except the reviewed multi-word makes
  AM General, Aston Martin, Land Rover. "AM General" and "HUMMER" are distinct official makes; "Ram" is distinct from "Dodge".
- Make-model = exact model string with the year removed (body type kept), e.g. "Audi S4 Sedan" merges 2007 + 2012.
  This merges only 7 pairs (Audi, Bentley, Dodge x2, Ford, Honda, Volkswagen), giving 189 subclasses; K_c (subclasses per make) drops
  in those 6 makes; the 19 makes with K_c = 1 are unchanged.
- `data/hierarchy.csv` (class_id = devkit class - 1, make_id, fine_id = make-model id, year, K_c), `data/make_model.csv` (one row per subclass).
- Ids (`make_id`, `fine_id`) are assigned in order of first appearance in `cars_meta.mat`.

## Splits (`data/splits/*.txt`, one image id per line; ids are `{official_split}_{fname stem}`)
| Split | Definition | n |
|---|---|---|
| train | official train minus val | 7,329 |
| val | 10% of official train, `StratifiedShuffleSplit` by class_id, seed 0 | 815 |
| test | official test; never used for tuning or model selection | 8,041 |
| test_A / test_B | stratified (class_id) halves of test, seed 0 | 4,020 / 4,021 |

Official classes (`class_id`) are used here **only** to stratify, which also stratifies the coarser make-model subclasses (the splits are unchanged by the 7 Oct switch to make-model). Training datasets (`lsgen/data/datasets.py`) return `(image, make_id)` only.

## Preprocessing (docs/PLAN.md A2b)
Derived files live outside git in `derived_root = /nvme/h/eioannou/data_p315/Stanford_Cars/lsgen_derived/`:

| Path | Content |
|---|---|
| `bbox15_{128,256}/{id}.png`, `full_cc_{128,256}/{id}.png` | crops (lossless PNG, compress_level 6, no metadata) |
| `metadata.parquet` | one row per image (see below) |
| `manifest_derived.json` | SHA256 of every derived file + provenance (summary committed in `data/manifests/derived_summary.json`) |
| `raw_index.parquet`, `crops_meta.parquet` | intermediate stage outputs |
| `duplicates/` | pHash codes, SSCD embeddings of raw images, test->train NN table |
| `weights/` | SSCD `disc_mixup` TorchScript |

`metadata.parquet` columns: id, path (bbox15_128 file), rel_path (raw), official_split, split, test_half, make_id, fine_id,
class_id, bbox_x1..y2 (devkit, 1-indexed inclusive), bbox_clipped, crop_x0..y1 (square window in 0-indexed original pixel
coords; extends outside the image where padded), side (window side in original px), scale_128/scale_256, pad_l/t/r/b
(original px), pad_fraction (padded area / window area), margin_used (= side / max(bbox w, h)), was_grayscale, raw_mode,
orig_W, orig_H, raw_sha256, near_duplicate, n_near_duplicates.

Determinism: a random subset of 300 images is regenerated and must match the written files byte for byte.

**Padding decision (30 Sep 2026).** The spec's pad gate (stop if > 10% of images have pad_fraction > 0.10) fails:
74% of images exceed it, because in 85% of photos the car's longer side is longer than the image's short side. We keep
A2b unchanged (whole car always inside, constant letterbox padding; median pad_fraction 0.19) rather than cutting the car's
ends. The gate is kept in the report (`pad_gate_action: warn`); the hard check is that no image is padded where the
window fits.

**Box crop vs whole image (18 Dec 2026).** MaskCon feeds the whole photo, resized to a square, with no bounding box.
`configs/eval_repr_maskcon_new_whole.yaml` scores the same frozen encoders on both inputs (`maskcon_new`, test, 211
conflicting images excluded; results in `reports/repr_maskcon_new_whole/`). Rule fixed before the run: a metric differs
if its two 95% CIs do not overlap; primary metrics ACC oracle K and whole-test Recall@1. Nothing is chosen from this.

| Encoder | ACC oracle K, box | whole | Recall@1, box | whole |
|---|---|---|---|---|
| DINOv3-B | 0.727 [0.700, 0.741] | 0.711 [0.698, 0.737] | 0.922 [0.916, 0.927] | 0.915 [0.909, 0.921] |
| DINOv3-L | 0.800 [0.772, 0.807] | 0.794 [0.772, 0.809] | 0.925 [0.920, 0.931] | 0.922 [0.916, 0.928] |
| CLIP-L | 0.674 [0.642, 0.690] | 0.660 [0.611, 0.660] | 0.771 [0.761, 0.779] | 0.742 [0.733, 0.752] |

No difference for DINOv3; for CLIP-L the whole image lowers Recall@1 only. The box crop stays the input.

## Near-duplicate audit
Raw images, 64-bit pHash (Hamming <= 4) OR SSCD disc_mixup cosine >= 0.75 (small_288 transform, GPU):
- official train vs test: `data/duplicates.csv` (marked in metadata as `near_duplicate`, never removed);
- within official test: `data/duplicates_within_test.csv` (`n_near_duplicates_within_test`); used by episodes.

Thresholds revised on 30 Sep 2026 after the first audit (initially pHash <= 8 / SSCD > 0.5 flagged 1,279 pairs, mostly
different photos of the same design). Raw scores are always kept in the CSVs.
The per-test-image nearest-train SSCD similarity (`duplicates/sscd_nn_test_to_train.parquet`) is the null distribution for G7.

## Conflicting data (decision 1 Oct 2026)
An image is "conflicting" if the same image appears under different hidden subclasses (make-model): byte-identical files, or a
flagged near-duplicate pair (train-test or within test) whose labels differ. All of them, in every split, are left out of
ALL experiments (training, evaluation, episodes, features): `data/splits/exclude.txt`, `metadata.exclude`;
`load_split` drops them by default. The raw files stay on disk and in `metadata.parquet`.
Every report and paper table must state this exclusion and the number of images removed per split.

## Label schemes and their exclusion lists (decision 21 Oct 2026)
`configs/labels.yaml`; a config picks one with `labels: <name>` (default `make`). `load_split(..., labels=...)` drops that scheme's list.

| Scheme | Coarse | Hidden subclass | Exclusion list | Excluded train / val / test |
|---|---|---|---|---|
| `make` | make (49) | make-model (189) | `exclude.txt` | 59 / 8 / 87 |
| `maskcon_old` (= `maskcon`) | 8 body types (`data/maskcon_coarse.csv`) | 196 official classes | `exclude.txt` | 59 / 8 / 87 |
| `maskcon_new` | 8 body types | 196 official classes | `exclude_maskcon_new.txt` | see `data/manifests/exclude_maskcon_new.json` |

Why `maskcon_new`: `exclude.txt` was built for make-model subclasses and only from train-test and within-test pairs. Under the 196 classes the
same photo appears under two years of one make-model (e.g. Bentley Continental GT Coupe 2007 / 2012, Dodge Caliber Wagon 2007 / 2012, 8 of them
byte-identical), and train-train / train-val pairs were never compared (e.g. BMW 6 Series / M6 Convertible, Aston Martin V8 Vantage /
Virage Convertible). Stage `exclude_maskcon_new` of `scripts/prepare_data.py` (`sbatch slurm/exclude_maskcon_new.sh`, CPU) compares all pairs
of the 16,185 raw images: byte-identical or SSCD cosine >= 0.75 with different official classes -> excluded (`data/duplicates_all.csv`).
pHash is not used: alone it flags different cars with the same studio layout. The list is `exclude.txt` plus these images, so features
extracted for the default splits cover every `maskcon_new` split (scripts drop the extra rows); the ~20 images in `exclude.txt` flagged only by
pHash stay excluded. The body-type mapping is the official one and is not corrected (e.g. Corvette ZR1, Gallardo Superleggera are
"Convertible"), to stay comparable with MaskCon. Single mislabelled photos (e.g. train_04070, a Volvo S60 labelled C30) are not removed.

## Episodes (use case B, Milestone 2)
`scripts/build_episodes.py --config configs/episodes.yaml` -> `data/episodes/*.json` (frozen; refuses to overwrite
without `--overwrite`), `data/episodes/manifest.json`, `reports/episodes.md`.
- `single_test_k{1,5,10}`: for every subclass (make-model) with >= k + 10 test images (after exclusions), 5 episodes: S = k test
  images, T = the remaining test images of that class.
- `single_train_k{1,5,10}`: S = k images from the `train` split (not val), T = all test images of the class.
- `mixed_k10`: two subclasses a, b of the same make, S = round(r*10) images of a + the rest of b, r in {0.2, 0.5, 0.8},
  5 episodes per (pair, ratio); all pairs per make, or a seeded sample of 10 if there are more; each subclass keeps
  >= 10 targets.
- S is redrawn (up to 100 times) to avoid any known near-duplicate pair between S and T; the remaining count is
  stored as `n_near_dup_S_T`. Each episode stores its own seed.
- Episode files contain fine ids (for evaluation). Methods receive only the support images.

## Native pipelines
`lsgen/data/native.py` (`native_finegan`, `native_c3gan`) only for reproducing published numbers; never used in comparison tables.
