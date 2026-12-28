# Sprint report, 21 Dec 2026 (rules: SPEC.md)

**Decision (22 Dec, after step 11): dropped.** The pre-written check on Living-17 and Entity-30 failed: the gate is wrong on Entity-30, neither dataset gains, and the Cars ACC gain
is not significant without augmented views. The sections before "Step 11" are the report of 21 Dec, unchanged.

Setting: coarse labels only, K unknown (existing pooled K-hat), frozen DINOv3-L, Cars `maskcon_new` and CIFAR-100, seeds 0-2 (step 4: seed 0). Validation and train images only;
test was not read. Conflicting images (`exclude.txt`) are excluded throughout. Fine labels only score, or give arms marked oracle. Nothing is committed.

## Idea and best arm
Learn which feature directions separate subclasses from the pseudo-groups of the *other* coarse classes (so a class cannot confirm its own errors), then train the ksub
head on similarity chained through the kNN graph of that space (`chain_cross`). `chain_dino` is the same trainer in the DINO space.

Val, mean of 3 seeds. ACC = the better of k-means / diffusion for each row (k-means unless marked d).

| | Cars mAP | Cars ACC | CIFAR-100 mAP | CIFAR-100 ACC |
|---|---|---|---|---|
| DINOv3-L | .800 | .843 d | .765 | .828 |
| ksub a2f | .824 | .829 | **.852** | **.848** |
| exemplar ksub | .848 | .842 d | .845 | .839 |
| chain_dino | .851 | .849 | .836 | .840 |
| **chain_cross** | **.865** | **.862** | .818 | .828 |
| chain_all | .857 | .848 | .841 | .824 |

Cars, `chain_cross`:
- Val against the best reference: mAP +.017 [.013, .021], ACC +.019 [.003, .035].
- Val against `chain_dino`: mAP +.014 [.011, .018], ACC +.013 [-.009, .034].
- Train images against the best reference: ACC +.019 [.012, .025] resampling images, **+.019 [-.005, .043] resampling subclasses**. Positive on 3 of 3 seeds.
- Separation: between-subclass variance ratio .550 (DINO .421, exemplar .501); effective rank within a subclass 2.95 (DINO 2.50), so no collapse; coverage .894 (DINO .854, or .890 with diffusion).

CIFAR-100, `chain_cross`: mAP -.034 [-.037, -.031], ACC -.020 [-.030, -.010] against ksub a2f.

## Every step
| step | question | outcome |
|---|---|---|
| 1 | Do other classes' groups give a useful similarity? | Cars yes, weakly (oracle mAP +.034). CIFAR-100 **no**: even true labels of the other classes lower mAP by .061 |
| 2 | Best grouping without training | Cars: cross-class space + diffusion, +.040 ACC over k-means. CIFAR-100: plain k-means is best |
| 3 | Train on pairs stable under augmentation and resampling | Fails on both; dropping unsettled pairs (`agree`) does not beat `soft` on Cars |
| 4 | K from a merge height shared between classes | Stops: starting from the true K on Cars, K error becomes 7.25 (seed 0) |
| 5 | Repeat step 1, no training | Round 3: Cars ACC +.013 [-.002, .029], CIFAR-100 -.013 [-.023, -.002]. Fails |
| 6 | `chain_cross` | Passes on Cars, fails on CIFAR-100, so fails the two-dataset rule |
| 7 | Fit the similarity on all classes, own included | Fails: CIFAR-100 ACC -.023 [-.033, -.013] |
| 8 | Can the data say, without labels, whether to share? | Sign right on both datasets, 3 of 3 seeds (Cars +.007 to +.008, CIFAR-100 -.052 to -.053) |
| 9 | Cars gain on train images | Confirmed when images are resampled, not when subclasses are |
| 10 | Is the gain from makes shared between body types? | Not supported: difference +.005 [-.040, .049] |

**Gated method (step 8 chooses `chain_cross` or `chain_dino`).** It meets the literal val rule: above the best reference on Cars; on CIFAR-100 -.008 [-.017, .001] ACC, not
entirely below 0. I do not count this as success: the gate was designed after CIFAR-100 had failed, two datasets cannot validate a two-way rule, and on CIFAR-100 it only
falls back to `chain_dino`, whose mAP is .016 below ksub a2f and which is slightly below exemplar ksub on train images (-.003 [-.005, -.002]).

## Limits
- About ten trained or iterated arms were compared on the same val images; the intervals do not correct for that. Steps 6-8 were designed after seeing earlier val results.
- Train-image scores are transductive: the head was trained on those images, without fine labels.
- The reason for the Cars gain is unknown (step 10).
- Novelty is not established. A brief search found no paper with this exact combination, but the parts are known: discovery from coarse labels (FALCON, arXiv 2406.11070), similarity
  transferred from labelled to novel classes (AutoNovel, arXiv 2106.15252), LDA/PLDA. No comparison with FALCON or other published methods was run here.

## Next, if continued (as written on 21 Dec; item 1 is done, see step 11)
1. Freeze `chain_cross` + gate and run Living-17 and Entity-30 val, predicting the gate's sign first. Drop the idea if the sign is wrong or no second dataset gains.
2. Only then Cars and CIFAR-100 test, once, with FALCON, SCGM and MaskCon beside it.
3. On CIFAR-100 the count matters more: DINO k-means ACC is .907 with the true K and .828 with pooled K-hat, a larger gap than any representation change here.

## Step 11: Living-17 and Entity-30 val (22 Dec)
Rules and prediction (score below 0 on both) were written first. Same recipe on all four datasets, without augmented views (BREEDS has none). Seeds 0-2, conflicting images excluded.

| | gate score | sharing (`chain_cross_na` - `chain_dino_na`), val mAP | same, ACC k-means | gate | selected arm against best reference, ACC |
|---|---|---|---|---|---|
| Cars | +.007 to +.008 | +.013 [.009, .017] | +.012 [-.003, .027] | right | +.011 [-.021, .043] |
| CIFAR-100 | -.052 to -.053 | -.022 [-.024, -.020] | -.020 [-.028, -.011] | right | -.010 [-.019, -.001] |
| Living-17 | -.018 to -.019 | +.001 [-.001, .002] | -.028 [-.033, -.023] | undecided | -.007 [-.012, -.003] |
| Entity-30 | -.013 to -.015 | +.0036 [.0032, .0041] | +.002 [.000, .004] | **wrong** | -.006 [-.008, -.003] |

- The predicted sign of the score was right on both, and it matched the mAP change in the *untrained* space on train images (Entity-30 -.015 to -.019). It does not predict the effect
  after training, which is what the gate has to decide.
- On Entity-30 even `chain_cross_na` (.888) is below ksub a2f (.891), so a better gate would not change the decision.
- Cars: ACC gain over the best reference was +.019 [.003, .035] with augmented views and is +.011 [-.021, .043] without. The mAP gain from sharing holds in both.
