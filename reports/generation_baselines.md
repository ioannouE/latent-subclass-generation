# Generation baselines: results so far (30 December 2026)

**DiT is the strongest published generator tested so far; REPA and RCG have only validation results.** On Stanford Cars, giving DiT better subclass labels raises
subclass fidelity a lot while FID does not move. REPA follows the requested body type best but starts copying training images early. RCG often draws the wrong body
type, because its published embedding hardly carries it. On CIFAR-100 only our own UNet has run.

> **TO COMPLETE: RCG on test.** The published RCG (Cars, coarse labels, seeds 0-2) is still running: training of seed 2 is job 557904, sampling and scoring of all three
> seeds is job 557905. When 557905 has finished, copy the means and standard deviations from `reports/generation_maskcon_new/rcg_coarse.md` into the row marked
> *pending* in table 1, revise the RCG paragraph, and delete this note.

## What was run

| Method | Code | Cars `maskcon_new` (8 body types, 196 subclasses) | CIFAR-100 (20 superclasses, 100 classes) |
|---|---|---|---|
| UNet latent diffusion | ours (MONAI) | test, 3 seeds | test, 3 seeds |
| DiT-B/2 | official, unmodified (`ed81ce2`) | test, 3 seeds | prepared |
| RCG (MoCo v3), DiT-B/2 | official, unmodified (`0c4433c`) | val pilot, seed 0; **test pending** | prepared |
| RCG with DINOv3-L | same code, our variant | val pilot, seed 0 | not planned |
| REPA, SiT-B/2 | official, unmodified (`67f7145`) | val pilot, seed 0; **test pending** | prepared |
| RAE | official code chosen (`a4d18c4`) | not started | not started |

Training uses the authors' scripts; sampling uses their models and samplers with our labels, drawn in the proportions of the training set. Every image that appears under conflicting
fine labels is excluded (Cars: 98 train / 12 val / 101 test; CIFAR-100: `data/cifar100/splits/exclude.txt`). Training length was chosen on val by the same fixed rule for every method.

**How to read the columns.** FID / KID: image quality, lower is better. Recall: diversity. Coarse acc: share of images showing the requested body type or superclass.
G3 TV: error in the subclass proportions, lower is better. Covered: share of subclasses generated. Copies: share of images that nearly duplicate a training image, against the rate of
real held-out images. CAS subclass: accuracy on real images of a subclass classifier trained on generated ones; with coarse labels only it cannot get far above one subclass per coarse class.

## 1. Cars, test (mean over 3 seeds)

| Generator | Conditioning labels | FID | KID | Recall | Coarse acc | G3 TV | Covered | Copies (real .130) | CAS subclass (real train .873) |
|---|---|---|---|---|---|---|---|---|---|
| UNet | coarse | 22.5 | .0158 | .419 | .720 | .265 | .68 | .031 | not scored |
| UNet | DINOv3-L clusters, estimated K | 21.1 | .0144 | .483 | .728 | .149 | .95 | .152 | not scored |
| UNet | DINOv3-L clusters, true K | 21.2 | .0145 | .480 | .719 | .148 | .95 | .162 | not scored |
| UNet | true subclasses (oracle) | 21.2 | .0146 | .485 | .720 | .130 | .97 | .164 | not scored |
| DiT | coarse | **11.1** | **.0063** | .450 | .803 | .253 | .78 | .038 | .067 |
| DiT | SimCLR clusters, true K | 11.4 | .0065 | .400 | **.864** | .128 | .99 | .116 | .485 |
| DiT | DINOv3-B clusters, true K | 11.8 | .0068 | .411 | .852 | .096 | .99 | .111 | .617 |
| DiT | DINOv3-L clusters, estimated K | 11.7 | .0068 | .418 | .852 | .096 | .99 | .109 | .618 |
| DiT | DINOv3-L clusters, true K | 11.9 | .0068 | .411 | .851 | .084 | 1.00 | .110 | .662 |
| DiT | KSub clusters, true K | 11.9 | .0070 | .414 | .840 | .079 | .99 | .100 | .666 |
| DiT | true subclasses (oracle) | 11.9 | .0068 | .414 | .847 | **.056** | 1.00 | .115 | **.747** |
| RCG, published | coarse | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |

- **Better subclass labels give better subclass generation, and FID does not show it.** From coarse to oracle labels CAS subclass goes from .067 to .747, while FID stays at 11.1-11.9.
- **Discovered clusters recover most of the gap.** DINOv3-L clusters with true K close 88% of the CAS gap between coarse and oracle labels; with estimated K, 81%.
- **KSub against frozen DINOv3-L clusters** shows no detectable difference in CAS (.666 against .662).
- DiT trains at 256 px and the UNet at 128 px, so the two are not a like-for-like comparison of architectures.

## 2. CIFAR-100, test (UNet only, mean over 3 seeds)

| Conditioning labels | FID | KID | Recall | Coarse acc | G3 TV | Covered | Copies (real .717) | CAS subclass (real train .861) |
|---|---|---|---|---|---|---|---|---|
| coarse | 28.8 | .0147 | .574 | .709 | .134 | .98 | .541 | .181 |
| DINOv3-L clusters, estimated K | 27.2 | .0134 | .602 | .741 | .077 | 1.00 | .558 | .559 |
| DINOv3-L clusters, true K | 27.3 | .0135 | .602 | .741 | .080 | 1.00 | .552 | .637 |
| true subclasses (oracle) | 27.4 | .0136 | .599 | .741 | .076 | 1.00 | .552 | .655 |

- Clusters with true K come close to the oracle (.637 against .655), but the oracle itself is far from real training images (.861): here the UNet is the main limit.

## 3. Cars, val pilots (coarse labels, seed 0)

One seed, scored on 803 images, so FID is higher than on test and small differences are not resolved. **Do not compare these rows with table 1.**

| Generator | Steps | FID | KID | Recall | Coarse acc | G3 TV | Covered | Copies (real .134) | CAS coarse / subclass |
|---|---|---|---|---|---|---|---|---|---|
| DiT | 75k | 27.6 | .0060 | **.573** | .795 | .262 | .63 | .035 | .804 / .072 |
| RCG, published | 50k | **26.7** | **.0054** | .480 | .452 | .256 | .44 | .139 | .595 / .051 |
| RCG with DINOv3-L (our variant) | 50k | 61.4 | .0299 | .309 | .753 | **.199** | **.88** | **.007** | .776 / .072 |
| REPA | 50k | 35.3 | .0125 | .417 | **.876** | .290 | .78 | .165 | **.833** / .077 |

- **REPA** draws the requested body type most often, but its images are worse than DiT's at the length our rule allows. Trained longer, its FID falls to 28.1 while copies rise from .165 (50k) to .408 (75k)
  and .772 (150k): the later gain comes with memorisation. The cause is not isolated: REPA's recipe also has no flips and stronger guidance.
- **RCG** has good FID and KID but the wrong body type in more than half of its images. A separate check places the loss in its MoCo v3 embedding: a linear probe on embeddings of real val
  images reads the body type in only .393 of them. Changing to RCG's own sampler did not change this (.464 before, .452 after).
- **RCG with DINOv3-L** recovers the body type (.753, within the .05 of DiT that was fixed beforehand as the criterion), but image quality collapses. Its embedding generator also memorises: .314 of its samples are near
  copies of training embeddings at the first checkpoint, where the limit is .10. It is not a usable generator as it stands.

## 4. Settings that differ from the papers

| Method | Difference |
|---|---|
| all | B/2 models (the papers' best are L/2 or XL/2); training length chosen on val; sampling labels in training proportions |
| DiT on Cars | 25 DDIM steps instead of the authors' 250-step sampler; their guidance default, 1.5, is kept |
| RCG | global batch 256 instead of 2,048 |
| RCG with DINOv3-L | our variant; 25 DDIM steps and guidance 1.5 |
| REPA | none beyond the first row; guidance 1.8 was published for the XL/2 model |

## Open

1. RCG on test (note at the top).
2. REPA on test (Cars, coarse labels): seeds 1 and 2 are training, seed 0 is the pilot at 50k steps. When scored, add `reports/generation_maskcon_new/repa_coarse.md` to table 1.
3. DiT on Cars with the authors' sampler: resampling only, no training.
4. DiT, REPA and RCG on CIFAR-100: prepared (`docs/EXPERIMENT_GENERATION.md`, "Official generators on CIFAR-100").
5. RAE: first check whether its ImageNet decoder reconstructs our images.

Full tables: `reports/generation_maskcon_new/<run>.md`, `reports/cifar100/generation/<run>.md`. Rules, commands and job ids: `docs/EXPERIMENT_GENERATION.md`. Metrics: `docs/METRICS.md`.
