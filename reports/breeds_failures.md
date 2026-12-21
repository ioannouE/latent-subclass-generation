# Where DINOv3-L and ksub fail on BREEDS (test)

15 Dec 2026, git `5a6d796`-dirty. Diagnostic only: every run was fixed before this analysis and nothing is chosen from it. Conflicting images are excluded
(test: Living-17 77, Entity-30 123), which leaves 3,323 and 11,877 test images. All numbers are means over seeds 0-2.

**Source.** The tables come from each run's own clusters (`<derived_root>/ksub_clusters/`), scored with `subclass_recall` (`lsgen/eval/neighbours.py`).
Coarse confusion, twin similarity and the figures come from `configs/ksub_failures_breeds_<subset>.yaml` (jobs 513977, 513260) and are in
`reports/breeds_<subset>/ksub_failures/` (figures are local only, not in git). Figures name the runs `known K` / `unknown K` for K / K-hat.

**Runs** (all on DINOv3-L)

| name here | K | Living-17 | Entity-30 |
|:--|:--|:--|:--|
| DINOv3-L, K | true K_c | k-means on frozen features | same |
| ksub, K | true K_c | `ta0025` (val choice) | `cifar_best` (val choice) |
| DINOv3-L, K-hat | estimated | `sil_full` | `stability` |
| ksub a2f, K-hat | estimated | trains with 2 x K-hat, reads out with the frozen K-hat | same |
| ksub a1, K-hat | estimated | trains with K-hat, re-estimates K on the trained z | same |

**Terms.** Matched share = share of a subclass's test images in its Hungarian-matched cluster. A subclass *fails* below 0.5. An image is *wrong* when it is
outside its subclass's matched cluster. When two subclasses share one cluster, only one gets the match, so the matched share says *that* a pair is merged,
not which of the two is harder.

## Summary

1. **With K known, few subclasses fail, and mostly the same kind for both methods.** DINOv3-L fails on 4 of 68 and 7 of 240 subclasses, ksub on 4 and 4.
   The errors are close pairs: ten pairs hold 50% of ksub's wrong images on Living-17 and 32% on Entity-30.
2. **ksub fixes a few pairs on Entity-30 and mostly trades errors on Living-17.**
3. **With K unknown, the cluster count is the main new problem.** Wrong images rise by 41% (Living-17) and 56% (Entity-30) for DINOv3-L, and by 43% and
   70% for a2f over ksub with known K. Both use the same K-hat.
4. **a1 breaks on Entity-30:** its re-estimated K is 4 instead of 8 in 39 of 90 superclass-seed cases, and 78 subclasses fail.
5. **Some of the worst pairs look limited by the data** (label noise, overlapping or mixed classes, cropping), not only by the method.
6. **Superclasses are rarely mixed up** (kNN coarse 0.99 on Living-17, 0.96-0.97 on Entity-30, every run): the failures are inside superclasses.
7. **When ksub with known K keeps a pair merged, training usually pulls the two closer** (palace / castle similarity 0.37 -> 0.93).

| subset | run | wrong images | failed subclasses | K too low / exact / too high (superclasses) |
|:--|:--|:--|:--|:--|
| Living-17 (17 x 4) | DINOv3-L, K | 13.7% | 4 / 68 | - |
| | ksub, K | 13.2% | 4 / 68 | - |
| | DINOv3-L, K-hat | 19.3% | 7 / 68 | 3.0 / 9.0 / 5.0 |
| | ksub a2f, K-hat | 18.8% | 7 / 68 | 3.0 / 9.0 / 5.0 |
| | ksub a1, K-hat | 16.4% | 4 / 68 | 3.0 / 11.3 / 2.7 |
| Entity-30 (30 x 8) | DINOv3-L, K | 9.7% | 7 / 240 | - |
| | ksub, K | 9.1% | 4 / 240 | - |
| | DINOv3-L, K-hat | 15.2% | 20 / 240 | 6.0 / 17.7 / 6.3 |
| | ksub a2f, K-hat | 15.5% | 18 / 240 | 6.0 / 17.7 / 6.3 |
| | ksub a1, K-hat | 34.2% | 78 / 240 | 21.3 / 7.3 / 1.3 |

## 1. DINOv3-L with known K

- **Living-17:** butterfly, monkey, domestic cat, wolf and fox hold 54% of the wrong images. Failed: sulphur butterfly (0.00, merged with cabbage
  butterfly), tiger cat (0.26, with Egyptian cat), titi (0.32, with howler monkey) and red wolf (0.49, split: the class also
  contains maned wolves, see section 5).
- **Entity-30:** the errors are spread out; the worst five superclasses hold 31%. Failed: palace (0.00, with castle), pickelhaube (0.06, with bearskin), ear
  (0.09, with corn), catamaran (0.22, with trimaran), wall clock (0.28, with analog clock), green snake (0.33, with green mamba) and
  combination lock (0.43, with padlock).
- Most subclasses are nearly perfect: 41 of 68 and 177 of 240 have a matched share of at least 0.9.

## 2. ksub with known K

| subset | fixed against DINOv3-L, K | newly failing | still failing |
|:--|:--|:--|:--|
| Living-17 | sulphur butterfly 0.00 -> 0.64, tiger cat 0.26 -> 0.55 | cabbage butterfly 1.00 -> 0.49, Egyptian cat 0.80 -> 0.43 | titi, red wolf |
| Entity-30 | ear 0.09 -> 0.82, green snake 0.33 -> 0.69, wall clock 0.28 -> 0.61, combination lock 0.43 -> 0.59 | corn 0.85 -> 0.38 | pickelhaube, palace, catamaran |

- **Both Living-17 "fixes" and the corn / ear one come with a loss on the twin.** Wrong images inside the pair barely move: Egyptian / tiger cat 35 -> 42 per seed,
  corn / ear 36 -> 35, analog / wall clock 40 -> 39. Cabbage / sulphur butterfly improves (49 -> 35), but cabbage then mixes with admiral (20 per seed).
- The butterfly result depends on the seed (sulphur 0.94 / 0.92 / 0.06, cabbage 0.32 / 0.34 / 0.82).
- **The errors are largely shared:** of the images ksub gets wrong in most seeds, 74% (Living-17) and 81% (Entity-30) are also wrong with DINOv3-L.

## 3. ksub and DINOv3-L with unknown K

What kind of error each wrong image is:

| subset | run | its subclass has no cluster (K too low or cluster used elsewhere) | in a surplus cluster (K too high) | in another subclass's cluster |
|:--|:--|:--|:--|:--|
| Living-17 | DINOv3-L, K-hat | 26% | 31% | 43% |
| | ksub a2f | 26% | 32% | 42% |
| | ksub a1 | 31% | 12% | 57% |
| Entity-30 | DINOv3-L, K-hat | 43% | 13% | 45% |
| | ksub a2f | 42% | 12% | 46% |
| | ksub a1 | 89% | 1% | 10% |

- **Living-17, K too low:** wolf (2 / 3 / 2 for 4), spider (3) and fox (3) in every run. Which subclass disappears varies: wolf spider for DINOv3-L and a1,
  garden spider for a2f; kit fox for DINOv3-L, red fox for a2f and a1.
- **Living-17, K too high:** monkey (10-11 for 4) and grouse (6-7) are split. a1 largely repairs this (monkey 4-6, grouse 5), which is why it has the fewest
  wrong images of the three unknown-K runs there. Butterfly is the exception where extra clusters help (0.65 -> 0.78), because they let the cabbage / sulphur pair separate.
- **Entity-30, a few collapses do most of the damage.** The stability estimator returns K = 2 for 8 in 5 of 90 superclass-seed cases: vegetable (seeds 0, 1),
  and serpentes, bony fish (seed 0) and vessel (seed 2). These 5 cases cause 63% of the wrong images DINOv3-L adds over known K, and 55% for a2f.
  Vegetable is unstable both ways (2 / 2 / 20): its mean K is a perfect 8.0 while its ACC own is 0.34, so a mean K-hat hides this.
- **Entity-30, a steady merge:** crustacean gets 6 in every seed; crayfish joins American lobster and rock crab joins another crab.
- **a1 on Entity-30:** 89% of wrong images belong to subclasses with no cluster. Superclasses that were easy collapse from 8 to 4: passerine 0.97 -> 0.50,
  aquatic bird 0.96 -> 0.50, barrier 0.95 -> 0.49. These are failures of the K estimate on z; a2f trains too and keeps them at 0.91-0.96.
- **a2f does not fix the count:** its readout reuses the frozen K-hat by design, so its wrong images match DINOv3-L's (18.8 vs 19.3%, 15.5 vs 15.2%).
  Its gain in milestone 3 is under the evaluator's own K-hat on z (R2), which is not what this report scores.

## 4. Coarse mix-ups and twin similarity

**Coarse mix-ups** (kNN@20 on train, macro mean over superclasses)

| subset | DINOv3-L | ksub, K | ksub a2f | ksub a1 | largest mix-ups |
|:--|:--|:--|:--|:--|:--|
| Living-17 | 0.992 | 0.990 | 0.988 | 0.990 | fox / wolf (2-3% each way, every run); ape -> monkey 1.0% -> 3.3% with a2f |
| Entity-30 | 0.964 | 0.969 | 0.966 | 0.970 | tableware / kitchen utensil / dish (2-4%); a2f: tableware -> kitchen utensil 3.7% -> 6.9%, garment -> footwear 1.0% -> 5.9% |

- DINOv3-L has one value per subset because its embedding does not depend on K.
- Entity-30: ksub with known K helps most on tableware (0.85 -> 0.90) and garment (0.91 -> 0.93). a2f lowers garment (0.91 -> 0.88).

**Twin similarity** (cosine of the two class means on test, seed 0; only pairs shown on the failure cards)

| run | subset | pair | DINOv3-L | this run |
|:--|:--|:--|:--|:--|
| ksub, K | Entity-30 | palace / castle | 0.37 | 0.93 |
| | | pickelhaube / bearskin | 0.52 | 0.92 |
| | | catamaran / trimaran | 0.90 | 0.94 |
| | | corn / ear | 0.92 | 0.92 |
| | Living-17 | cabbage / sulphur butterfly | 0.54 | 0.84 |
| | | Egyptian / tiger cat | 0.68 | 0.81 |
| | | titi / howler monkey | 0.59 | 0.70 |
| ksub a2f | Entity-30 | crayfish / American lobster | 0.66 | 0.30 |
| | | rock / fiddler crab | 0.72 | 0.57 |
| | | water jug / coffee mug | 0.43 | 0.25 |
| | | acorn / spaghetti squash | 0.50 | 0.94 |
| | Living-17 | red / kit fox | 0.91 | 0.65 |
| | | coyote / white wolf | 0.53 | 0.04 |
| | | Egyptian / tiger cat | 0.68 | 0.80 |

- **Known K: ksub reinforces its own merges.** Six of the seven merged pairs move closer and one stays. Palace / castle and pickelhaube / bearskin were
  only moderately similar before training. This fits the loss, which pulls together images that share a cluster.
- **a2f: several merges are in the readout, not in z.** Crayfish / lobster, rock / fiddler crab, red / kit fox and coyote / white wolf move apart in z but still
  share a cluster, because the frozen K-hat is too low there. Other pairs (acorn / spaghetti squash, the cats) do move closer.
- The pairs were picked because they fail, so this says nothing about the average pair.

## 5. Why the worst pairs fail (10 random test images per class, by eye)

This is a small sample and an impression, not a measurement.

| likely cause | classes | what the sample shows |
|:--|:--|:--|
| overlapping definitions | corn / ear, analog / wall clock, palace / castle | both "corn" and "ear" are mostly corn cobs; several analog clocks hang on a wall; some palaces are fortified castles |
| two species in one class | red wolf | the ImageNet class is "red wolf, maned wolf"; about 4 of 10 are maned wolves. ksub's cluster for it holds 23 of its 47 images, seemingly mostly maned wolves, and only 3 coyotes: a split, not a merge |
| label noise | tiger cat, titi | 2 of 10 "tiger cat" are tigers; 4 of 10 "titi" look like squirrel monkeys |
| centre crop | pickelhaube | in about 3 of 10 the helmet is cut off and only the uniform is visible; most are old black-and-white soldier photos |
| real fine detail | kit / red fox, catamaran / trimaran, Egyptian / tiger cat | young foxes look alike; the number of hulls is often hidden; both cat classes are mostly tabbies |
| visible but not used | cabbage / sulphur butterfly | white vs yellow wings: easy to see, yet k-means with K = 4 merges them in every seed |

Only the last row clearly points to the clustering. For the others, better features or training may have limited room.

## 6. What follows

1. **Unknown K matters most.** A stability estimate that cannot collapse to K = 2, or is averaged over seeds, targets more than half of the added Entity-30 errors.
   This is a suggestion from test, so any such rule must be chosen on val.
2. **Report K-hat per seed**, not as a mean (vegetable).
3. **Do not use a1 with the stability estimator** on data like Entity-30.
4. **State the ceiling:** give ACC with the overlapping pairs merged next to the main number. The pair list must be fixed from class definitions, not from these errors.

**Not answered here:** whether wrong images sit at the edge of their subclass, and whether a supervised probe separates the failing pairs. The figure jobs
do not measure either.

## Figures

In `reports/breeds_living17/ksub_failures/` and `reports/breeds_entity30/ksub_failures/`:

| file | shows |
|:--|:--|
| `overview.png` | ACC own, kNN coarse and K per superclass and run |
| `subclasses.png` | matched share of every subclass |
| `contingency.png` | subclass x cluster for the four weakest superclasses, DINOv3-L vs ksub with known K |
| `coarse.png`, `coarse_errors.png` | coarse mix-ups as matrices and as images |
| `cards_<run>.png`, `cards_<run>_vs_ref.png` | images of the failing subclasses and what they are merged with |

## Tables

ACC own is the share of correct images. **Bold** = failed (< 0.5). Partner = the other subclass with most images in its largest cluster (seed 0).

### Living-17: ACC own per superclass

| superclass | DINOv3-L, K | ksub, K | DINOv3-L, K-hat | ksub a2f, K-hat | ksub a1, K-hat | K-hat used by DINOv3-L and a2f (seeds) | a1 readout K-hat (seeds) |
|:--|:--|:--|:--|:--|:--|:--|:--|
| butterfly | 0.65 | 0.67 | 0.78 | 0.80 | 0.88 | 4 / 5 / 7 | 4 / 4 / 4 |
| monkey | 0.72 | 0.71 | 0.52 | 0.58 | 0.72 | 11 / 10 / 11 | 4 / 6 / 5 |
| domestic cat | 0.76 | 0.72 | 0.73 | 0.69 | 0.76 | 4 / 4 / 6 | 4 / 4 / 4 |
| fox | 0.80 | 0.82 | 0.71 | 0.71 | 0.71 | 3 / 3 / 3 | 3 / 3 / 3 |
| wolf | 0.81 | 0.80 | 0.47 | 0.54 | 0.46 | 2 / 3 / 2 | 2 / 3 / 2 |
| turtle | 0.85 | 0.88 | 0.85 | 0.86 | 0.88 | 4 / 4 / 4 | 4 / 4 / 4 |
| crab | 0.85 | 0.84 | 0.85 | 0.83 | 0.83 | 4 / 4 / 4 | 4 / 4 / 4 |
| snake | 0.86 | 0.87 | 0.81 | 0.80 | 0.84 | 5 / 5 / 5 | 4 / 5 / 4 |
| salamander | 0.88 | 0.87 | 0.88 | 0.86 | 0.87 | 4 / 4 / 4 | 4 / 4 / 4 |
| beetle | 0.89 | 0.93 | 0.89 | 0.89 | 0.93 | 4 / 4 / 4 | 4 / 4 / 4 |
| spider | 0.91 | 0.92 | 0.67 | 0.74 | 0.68 | 3 / 3 / 3 | 3 / 3 / 3 |
| lizard | 0.93 | 0.93 | 0.86 | 0.85 | 0.88 | 5 / 5 / 5 | 5 / 4 / 5 |
| bear | 0.93 | 0.92 | 0.93 | 0.92 | 0.92 | 4 / 4 / 4 | 4 / 4 / 4 |
| grouse | 0.93 | 0.93 | 0.81 | 0.77 | 0.88 | 6 / 7 / 7 | 5 / 5 / 5 |
| ape | 0.94 | 0.95 | 0.94 | 0.95 | 0.95 | 4 / 4 / 4 | 4 / 4 / 4 |
| dog | 0.97 | 0.98 | 0.97 | 0.97 | 0.98 | 4 / 4 / 4 | 4 / 4 / 4 |
| parrot | 0.99 | 1.00 | 0.99 | 0.99 | 0.99 | 4 / 4 / 4 | 4 / 4 / 4 |

### Living-17: every subclass that fails in at least one run other than a1

| superclass | subclass | DINOv3-L, K | ksub, K | DINOv3-L, K-hat | ksub a2f, K-hat | ksub a1, K-hat | main partner (DINOv3-L, K) | main partner (a2f) |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| butterfly | cabbage butterfly | 1.00 | **0.49** | 0.99 | 0.63 | 0.96 | sulphur butterfly | admiral |
| butterfly | sulphur butterfly | **0.00** | 0.64 | 0.67 | 0.93 | 0.80 | cabbage butterfly | cabbage butterfly |
| domestic cat | Egyptian cat | 0.80 | **0.43** | 0.65 | **0.46** | 0.63 | tiger cat | tiger cat |
| domestic cat | tiger cat | **0.26** | 0.55 | **0.31** | 0.53 | 0.51 | Egyptian cat | Egyptian cat |
| fox | kit fox | 0.55 | 0.72 | **0.00** | 0.90 | 0.90 | red fox | red fox |
| fox | red fox | 0.73 | 0.65 | 0.88 | **0.00** | **0.00** | kit fox | kit fox |
| monkey | marmoset | 0.90 | 0.80 | **0.41** | **0.43** | **0.44** | titi | - |
| monkey | spider monkey | 0.70 | 0.67 | **0.31** | **0.34** | 0.56 | titi | - |
| monkey | titi | **0.32** | **0.36** | 0.54 | 0.82 | 0.92 | howler monkey | spider monkey |
| spider | garden spider | 0.84 | 0.88 | 0.86 | **0.00** | 0.88 | black and gold garden spider | wolf spider |
| spider | wolf spider | 0.90 | 0.92 | **0.00** | 0.97 | **0.00** | black and gold garden spider | garden spider |
| wolf | coyote | 0.89 | 0.84 | **0.30** | **0.27** | **0.00** | red wolf | white wolf |
| wolf | red wolf | **0.49** | **0.49** | 0.55 | **0.00** | 0.53 | coyote | timber wolf |
| wolf | timber wolf | 0.92 | 0.94 | **0.00** | 0.89 | 0.60 | red wolf | red wolf |

### Entity-30: ACC own per superclass

| superclass | DINOv3-L, K | ksub, K | DINOv3-L, K-hat | ksub a2f, K-hat | ksub a1, K-hat | K-hat used by DINOv3-L and a2f (seeds) | a1 readout K-hat (seeds) |
|:--|:--|:--|:--|:--|:--|:--|:--|
| building | 0.80 | 0.81 | 0.76 | 0.77 | 0.80 | 10 / 6 / 6 | 8 / 6 / 6 |
| saurian | 0.81 | 0.85 | 0.81 | 0.85 | 0.81 | 8 / 8 / 8 | 7 / 7 / 8 |
| vessel | 0.83 | 0.84 | 0.63 | 0.61 | 0.64 | 9 / 8 / 2 | 8 / 8 / 2 |
| fruit | 0.83 | 0.86 | 0.89 | 0.84 | 0.90 | 7 / 7 / 7 | 7 / 7 / 7 |
| vegetable | 0.83 | 0.84 | 0.34 | 0.35 | 0.41 | 2 / 2 / 20 | 2 / 2 / 9 |
| motor vehicle | 0.85 | 0.85 | 0.83 | 0.84 | 0.59 | 8 / 7 / 8 | 4 / 7 / 4 |
| measuring instrument | 0.85 | 0.87 | 0.85 | 0.85 | 0.50 | 8 / 8 / 8 | 4 / 4 / 4 |
| headdress | 0.85 | 0.86 | 0.85 | 0.83 | 0.50 | 8 / 9 / 9 | 4 / 4 / 4 |
| tableware | 0.86 | 0.89 | 0.81 | 0.83 | 0.75 | 7 / 7 / 7 | 7 / 5 / 7 |
| serpentes | 0.86 | 0.89 | 0.66 | 0.63 | 0.54 | 2 / 8 / 8 | 2 / 4 / 8 |
| kitchen utensil | 0.87 | 0.88 | 0.79 | 0.81 | 0.66 | 8 / 10 / 10 | 8 / 5 / 5 |
| arachnid | 0.88 | 0.88 | 0.86 | 0.91 | 0.65 | 8 / 8 / 9 | 4 / 8 / 5 |
| sports equipment | 0.88 | 0.90 | 0.88 | 0.86 | 0.86 | 9 / 9 / 9 | 8 / 7 / 9 |
| crustacean | 0.89 | 0.88 | 0.68 | 0.72 | 0.70 | 6 / 6 / 6 | 6 / 6 / 6 |
| tool | 0.91 | 0.91 | 0.86 | 0.87 | 0.62 | 10 / 7 / 10 | 4 / 7 / 4 |
| footwear | 0.91 | 0.91 | 0.91 | 0.84 | 0.63 | 8 / 8 / 8 | 4 / 4 / 8 |
| home appliance | 0.92 | 0.91 | 0.88 | 0.90 | 0.76 | 9 / 9 / 8 | 4 / 9 / 8 |
| primate | 0.93 | 0.94 | 0.93 | 0.94 | 0.57 | 8 / 8 / 8 | 4 / 4 / 6 |
| musical instrument | 0.94 | 0.94 | 0.94 | 0.92 | 0.65 | 8 / 8 / 8 | 4 / 4 / 8 |
| neckwear | 0.94 | 0.93 | 0.93 | 0.92 | 0.79 | 8 / 8 / 9 | 8 / 4 / 8 |
| electronic equipment | 0.95 | 0.95 | 0.95 | 0.95 | 0.65 | 8 / 8 / 8 | 8 / 4 / 4 |
| garment | 0.95 | 0.95 | 0.95 | 0.94 | 0.79 | 8 / 8 / 8 | 4 / 8 / 8 |
| insect | 0.95 | 0.95 | 0.95 | 0.95 | 0.65 | 8 / 8 / 8 | 4 / 8 / 4 |
| barrier | 0.96 | 0.95 | 0.92 | 0.92 | 0.49 | 8 / 8 / 10 | 4 / 4 / 4 |
| dish | 0.96 | 0.95 | 0.96 | 0.94 | 0.64 | 8 / 8 / 8 | 8 / 4 / 4 |
| passerine | 0.96 | 0.97 | 0.96 | 0.96 | 0.50 | 8 / 8 / 8 | 4 / 4 / 4 |
| bony fish | 0.96 | 0.96 | 0.71 | 0.70 | 0.72 | 2 / 9 / 9 | 2 / 9 / 8 |
| aquatic bird | 0.97 | 0.96 | 0.97 | 0.91 | 0.50 | 8 / 8 / 8 | 4 / 4 / 4 |
| carnivore | 0.98 | 0.98 | 0.98 | 0.99 | 0.82 | 8 / 8 / 8 | 8 / 8 / 4 |
| ungulate | 0.98 | 0.99 | 0.98 | 0.99 | 0.66 | 8 / 8 / 8 | 4 / 4 / 8 |

### Entity-30: every subclass that fails in at least one run other than a1

| superclass | subclass | DINOv3-L, K | ksub, K | DINOv3-L, K-hat | ksub a2f, K-hat | ksub a1, K-hat | main partner (DINOv3-L, K) | main partner (a2f) |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| bony fish | eel | 0.80 | 0.77 | **0.49** | 0.50 | 0.57 | - | rock beauty |
| building | beacon | 0.98 | 0.97 | 0.97 | **0.49** | 0.97 | - | - |
| building | grocery store | 0.90 | 0.86 | **0.29** | 0.62 | **0.28** | - | butcher shop |
| building | palace | **0.00** | **0.07** | **0.26** | **0.27** | **0.29** | castle | castle |
| crustacean | crayfish | 0.96 | 0.98 | **0.00** | **0.00** | **0.00** | American lobster | American lobster |
| crustacean | rock crab | 0.90 | 0.81 | **0.00** | **0.00** | **0.00** | fiddler crab | fiddler crab |
| footwear | clog | 0.60 | 0.59 | 0.60 | **0.23** | **0.20** | Loafer | Loafer |
| fruit | corn | 0.85 | **0.38** | 0.96 | 0.87 | 0.99 | ear | strawberry |
| fruit | ear | **0.09** | 0.82 | **0.00** | **0.21** | **0.00** | corn | corn |
| headdress | pickelhaube | **0.06** | **0.06** | **0.06** | **0.06** | **0.00** | bearskin | cowboy hat |
| measuring instrument | wall clock | **0.28** | 0.61 | **0.28** | **0.44** | 0.99 | analog clock | analog clock |
| motor vehicle | convertible | 0.62 | 0.63 | **0.41** | **0.42** | **0.00** | police van | police van |
| serpentes | green snake | **0.33** | 0.69 | **0.22** | **0.34** | **0.11** | green mamba | garter snake |
| tableware | water jug | 0.77 | 0.81 | **0.00** | **0.00** | **0.00** | water bottle | coffee mug |
| tool | combination lock | **0.43** | 0.59 | **0.33** | 0.65 | **0.00** | padlock | screwdriver |
| vegetable | acorn squash | 0.89 | 0.91 | **0.13** | **0.13** | **0.30** | spaghetti squash | spaghetti squash |
| vegetable | artichoke | 0.61 | 0.63 | **0.16** | **0.16** | **0.21** | cardoon | cauliflower |
| vegetable | butternut squash | 0.94 | 0.93 | **0.19** | **0.31** | **0.30** | spaghetti squash | spaghetti squash |
| vegetable | cauliflower | 0.99 | 0.96 | **0.23** | 0.99 | 0.58 | zucchini | cardoon |
| vegetable | cucumber | 0.83 | 0.82 | **0.13** | **0.10** | **0.24** | zucchini | cauliflower |
| vegetable | spaghetti squash | 0.84 | 0.88 | **0.18** | **0.49** | 0.60 | acorn squash | acorn squash |
| vegetable | zucchini | 0.58 | 0.62 | 0.82 | **0.09** | **0.43** | cucumber | cauliflower |
| vessel | catamaran | **0.22** | **0.27** | **0.14** | **0.13** | **0.20** | trimaran | trimaran |
| vessel | yawl | 0.70 | 0.71 | **0.47** | 0.87 | 0.85 | - | - |


