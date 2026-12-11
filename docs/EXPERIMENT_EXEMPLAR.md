# Exemplar similarity instead of subclasses (no K in training)

Idea (11 Dec 2026). Frozen DINOv3 is right locally (Cars `maskcon_new` Recall@1 0.935) but clusters worse (ACC 0.800 with true K, 0.660 with K-hat),
and only 66% of an image's same-subclass images are among its 30 nearest (docs/EXPERIMENT_PATCHMATCH.md). So instead of assigning images to
subclasses, work with a similarity between images, as exemplar models of categorisation do (GCM: Nosofsky 2011). GCM itself needs category
labels; here only the coarse label is used (it selects the images that are compared), and K is never needed.
With equal attention, a GCM kernel on DINO ranks images as cosine does, so the question is whether *chaining* similarity through
neighbours does better. Conflicting images (Cars `maskcon_new` 211, CIFAR-100 90) are left out of every run (`load_split`).

## Milestones (stop and report after each)
- **M0 Gate** (below): training-free.
- **M1 DeepDPM baseline**: a published method that learns K (Ronen et al., CVPR 2022), per coarse class on frozen DINOv3-L, against k-means
  with K-hat. A baseline for the K-learning question, run whatever M0 gives.
- **M2 Exemplar ksub** (only if M0 passes): ksub's within-class loss with the chained similarity as pair weights instead of the prototypes' r_i . r_j.
- **M3 Exemplar-conditioned generation** (use case B): given a support set S, draw train exemplars of its coarse class with
  p(j | S) proportional to (sum_{s in S} sim(s, j))^gamma and condition the DiT on their embeddings. sim = chained if M0 passes, else cosine.

Order (11 Dec 2026): M2 before M1. M1-M3 get their own spec here, with rules fixed, before they run.

## M0: gate
`sbatch slurm/exemplar_gate.sh` (`configs/exemplar_gate.yaml`, `scripts/exemplar_gate.py`; CPU). Cars `maskcon_new` and CIFAR-100. Each val image
queries the train images of its coarse class; fine labels only score. Val alone is too small for this (Cars: about 4 images per subclass). Test is not used.

**Similarities** (`lsgen/methods/exemplar.py`), on L2-normalised frozen features:
- `cosine`: the reference.
- `selftuned`: exp(-d^2 / (s_i s_j)), s = distance to the 15th neighbour (a GCM kernel with a sensitivity per image).
- `chain<t>`: enter the class's 15-NN graph (docs/EXPERIMENT_CLUSTERING.md) at the query's 15 nearest images, take t in {1, 2, 4, 8}
  random-walk steps, divide by node degree; images not reached are ordered by cosine.

**Metric** (`lsgen/eval/retrieval.py`): mAP of same-subclass retrieval, macro over coarse classes, 95% CI from 1000 resamples of the queries within
class; also p@5 and recall@30. New metric, so two checks come first: `random` scores must fall to chance, and `cosine` must order
the encoders as R2 does (DINOv3-L >= DINOv3-B > CLIP-L). If either fails, the gate is not read.

**Rule, fixed before any run** (DINOv3-L): t is the one with the highest mAP gain over `cosine` on Cars. Go if that gain is >= 0.02 with its CI above 0,
and the same t does not lower mAP on CIFAR-100 (gain >= 0). Otherwise stop: no M2, and M3 uses cosine. `selftuned` is reported only.

Limits, known in advance: t is picked on the Cars val queries that also test it (4 options); subclasses DINO itself confuses cannot be separated by chaining.

**Result (11 Dec 2026; job 502198, git `8ef1f71`-dirty): go, t = 8.** `reports/exemplar_gate_maskcon_new_val/`, `reports/cifar100/exemplar_gate_val/`.
803 / 4,995 val queries; conflicting images excluded. DINOv3-L, macro:

| | Cars mAP | p@5 | recall@30 | CIFAR-100 mAP | p@5 |
|---|---|---|---|---|---|
| random | 0.068 | 0.049 | 0.047 | 0.203 | 0.202 |
| cosine | 0.800 | 0.902 | 0.647 | 0.765 | **0.927** |
| selftuned | 0.800 | **0.908** | 0.636 | 0.706 | 0.916 |
| chain1 | 0.816 | 0.890 | 0.662 | 0.754 | 0.908 |
| chain2 | 0.843 | 0.894 | 0.672 | 0.765 | 0.918 |
| chain4 | 0.855 | 0.890 | 0.680 | 0.814 | 0.921 |
| **chain8** | **0.858** | 0.879 | **0.683** | **0.851** | 0.922 |
| chain8 gain in mAP (95% CI) | +0.058 [0.050, 0.066] | | | +0.086 [0.083, 0.089] | |

- **Checks pass:** random is at chance, and cosine orders the encoders as R2 does (Cars mAP L 0.800 > B 0.704 > CLIP-L 0.533; CIFAR-100 0.765 / 0.680 / 0.471).
- **The gain is broad:** positive in 7 of 8 body types with a CI above 0 (Wagon +0.002, 24 queries), and in 19 of 20 superclasses
  (fruit_and_vegetables -0.010). It includes the classes whose K-hat is too low: Cab +0.099, trees +0.139, food_containers +0.111, small_mammals +0.109.
- **It trades the nearest neighbours for reach:** p@5 falls slightly (Cars -0.023, CIFAR-100 -0.005). Chaining finds more of the subclass, not better nearest neighbours.
- `selftuned`, the GCM kernel without chaining, does not help (0.000 Cars, -0.059 CIFAR-100).
- t = 8 is the longest chain tried, so the best t may be longer. t stays 8: the grid was fixed in advance.
- Not shown: that training on this similarity improves z. Diffusion-map clustering already uses chaining and beats k-means only in some settings.

## M2: exemplar ksub (spec, 11 Dec 2026, before any code or run)
Does training on the chained similarity give a better embedding z, with no K anywhere in training? Run before M1. Val only; DINOv3-L, seeds 0-2, Cars
`maskcon_new` and CIFAR-100. Conflicting images excluded (211 / 90).

**Method.** ksub without prototypes: same head, batches, optimiser, temperatures and loss weights (L_coarse 0.1, L_sub 1, L_var 1) as the `a2f` runs. Changes:
- **Pair weights.** w_ij = r_i . r_j becomes the chained similarity (P^9 D^-1)_ij on the class's frozen train features, 15-NN graph, computed once. Nine steps
  from the image itself = the gate's entry hop plus t = 8. Used as `sub_loss` uses w: pairs of one coarse class, rows normalised over the batch.
- **L_var.** ksub's floor per (class, prototype) group becomes one per anchor: the same trace-covariance ratio, weighted by the anchor's row w_i.
- No K-hat, prototypes, EMA or refresh.

**Arms.** `exemplar` (above); `exemplar_cos`, the ablation without chaining: w_ij = exp(cos(f_i, f_j) / 0.05). References, all existing settings: frozen
DINOv3-L with k-means, frozen + diffusion maps, `a2f`; known-K ksub as the upper reference (uses K).

**Metrics.** Primary: R2 ACC K-hat of z. Secondary: R2 ACC oracle K, R5 ARI boot, R4 var ratio, R1 coarse probe, and the gate's mAP with cosine on z
(reported next to frozen cosine and frozen `chain8`). No "ACC own": the method has no clusters.

**Rule.** `exemplar` goes to test if, on val ACC K-hat, it beats both frozen references by more than twice its seed std on at least one dataset and is not
below either by more than that on the other. Otherwise stop, and use the chained similarity training-free (M3). If `exemplar_cos` is within one seed
std of `exemplar`, chaining is not what helps, and that is reported.

**Risks, stated in advance.**
- Cars batches hold 32 images per body type, of up to 50 subclasses: many anchors have no true partner in the batch, and row normalisation then puts the
  full weight on a wrong one. Known-K ksub has the same problem; batch 1024 runs exist (docs/EXPERIMENT_KSUB.md).
- The targets are fixed and label-free, so z can at best absorb the chained similarity; if z's mAP stays below frozen `chain8`, training lost some of it.
- Subclasses DINO confuses stay confused; R2 ACC K-hat still estimates K at scoring time, and Cars val is small.
