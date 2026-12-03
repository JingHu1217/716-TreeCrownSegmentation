# TreeCrown Delineation Ablation Report

Desmond Wang, 2026-11-19. For discussion with Jing Hu.

## Summary

We ran four ablations on the question "does a second photo date (Sept 28) help a fine-tuned SAM 2.1 outline tree crowns, beyond Sept 2 alone?". The first three combine the two dates on the 0.8 m feature grid; the fourth combines them on the 0.2 m feature grid instead.

1. **Box prompts, whole-crown scores.** No method is more than 0.003 overlap above Sept 2 alone.
2. **Box prompts, touching-crown scores.** Focusing the scoring on borders between neighbouring crowns does not change that. The largest gain is +0.008.
3. **Point prompts, all scores.** Gains roughly double, and the ranking changes: Temporal Affinity is now ahead of attention. The gain concentrates at borders between crowns of *different* species (+0.024), with a cost at borders between crowns of the *same* species (more spill into the neighbour).
4. **Point prompts, fusion on the 0.2 m grid instead of the 0.8 m grid.** The gains almost disappear: no method is more than 0.002 overlap above Sept 2 alone, and the gain at different-species borders falls from +0.024 to +0.004 for Temporal Affinity. For most methods the small remaining gain stays when Sept 28 is replaced by a copy of Sept 2, so it does not come from the second date.

All gains on whole-crown scores remain under 0.01.

## Setup

- **Data:** Quebec Trees. Test zone 3: 4,058 whole crowns in 33 tiles. Validation: 937 crowns. Tiles are 1024 × 1024 pixels at 5 cm.
- **Model:** SAM 2.1 base+, frozen image encoder, fine-tuned mask decoder plus a fusion block. Training settings are those of `code/train_fusion.py`, unchanged: 15 epochs, 16 crowns per step, best epoch chosen on the validation edge score.
- **Fusion grid:** the two dates are combined on the 64 × 64 feature grid, where one cell covers 0.8 m. The multi-scale version of Temporal Affinity also combines them on the 0.4 m grid.
- **Box prompt:** the crown's bounding box with each side shifted at random by up to 10% (the same fixed boxes for every method).
- **Point prompt:** one click inside the crown. Training uses a random pixel from the crown's inner part (at least half as far from the edge as the deepest pixel), drawn again at every step. Scoring uses two fixed points per crown: the *centre point* (the pixel farthest from the edge) and a *random inner point* (drawn once). Details are in `tool/POINT_PROMPTS.md` on the `points-ember` branch.
- **Seeds:** stated per table. Where three seeds exist, scores are averaged over seeds per crown before comparing.
- **Ranges:** values in square brackets are 95% ranges from resampling tiles 5,000 times, for the change against Sept 2 alone on the same crowns.

### Scores

- **Overlap:** intersection over union between the predicted and the hand-drawn crown.
- **Edge score:** F-score between predicted and true outline, with a 10 cm tolerance.
- **Touching pair:** crown A and a neighbour B whose outline lies within 10 cm of A's outline. The test zone has 7,738 such pairs of different species and 4,283 of the same species.
- **Shared edge score:** the edge score restricted to the part of A's outline that it shares with B.
- **Spill:** the share of A's true area that the prediction for A places inside B, in percent. Lower is better.

## Ablation 1: box prompts, whole-crown scores

Test zone, 4,058 crowns.

| Method | Overlap | Edge score | Seeds | Run by |
| --- | --- | --- | --- | --- |
| SAM without fine-tuning | 0.751 | 0.617 | – | Jing |
| Sept 2 alone | 0.798 | 0.709 | 3 | both |
| Sept 28 alone | 0.732 | 0.533 | 1 | Jing |
| Late fusion | 0.791 | 0.670 | 1 | Desmond |
| Average | 0.792 | 0.694 | 1 | Jing |
| Join | 0.799 | 0.711 | 1 | Jing |
| Difference | 0.798 | 0.709 | 1 | Jing |
| Temporal Affinity | 0.799 | 0.711 | 1 | Jing |
| Temporal Affinity + teaching | 0.798 | 0.709 | 1 | Desmond |
| Temporal Affinity, multi-scale | 0.798 | 0.710 | 1 | Desmond |
| Attention | 0.801 | 0.713 | 3 | Desmond |

With three seeds each, attention is above Sept 2 alone by +0.002 overlap [+0.002, +0.003] and +0.004 edge score [+0.003, +0.005]. Every attention run is above every Sept 2 run. The spread between seeds is about 0.001, so differences of 0.001 between one-seed rows carry no information.

## Ablation 2: box prompts, touching-crown scores

Test zone, one seed (seed 0), change against Sept 2 alone.

| Method | Shared edge, different species | Shared edge, same species | Spill into different species | Spill into same species |
| --- | --- | --- | --- | --- |
| Sept 2 alone (value) | 0.685 | 0.629 | 1.69% | 2.40% |
| Sept 28 alone | −0.194 | −0.177 | +0.92 | +1.03 |
| Late fusion | −0.053 | −0.052 | +0.04 | +0.09 |
| Average | −0.012 [−0.017, −0.008] | −0.018 [−0.024, −0.010] | 0.00 | +0.19 |
| Difference | −0.002 [−0.004, +0.001] | −0.005 [−0.008, −0.002] | −0.09 | −0.06 |
| Join | −0.003 [−0.005, −0.000] | −0.004 [−0.008, −0.001] | −0.16 | −0.11 |
| Attention | +0.008 [+0.007, +0.010] | +0.005 [+0.001, +0.008] | −0.05 | −0.01 |
| Temporal Affinity | +0.006 [+0.003, +0.008] | +0.001 [−0.002, +0.004] | −0.10 | +0.07 |
| Temporal Affinity + teaching | 0.000 [−0.002, +0.003] | −0.004 [−0.007, +0.000] | −0.13 | −0.04 |
| Temporal Affinity, multi-scale | −0.002 [−0.005, +0.000] | −0.004 [−0.006, −0.001] | −0.22 | −0.07 |

Notes on this table:
- Average, difference, join and plain Temporal Affinity were retrained on Desmond's laptop with the unchanged code and seed 0, because the trained models from the first round were not available there. Their whole-crown scores reproduce the first round within 0.002 (overlap / edge score: average 0.793 / 0.695, join 0.797 / 0.709, difference 0.797 / 0.707, Temporal Affinity 0.799 / 0.711).
- The reference is the Sept 2 model retrained with seed 0 on the same laptop. Sept 28 alone and late fusion use the two models in `weights/` and are compared against the Sept 2 model there (0.686 / 0.629, 1.67% / 2.33%).
- With three seeds, attention's gain at different-species borders is +0.006, of which +0.004 remains when Sept 28 is replaced by a copy of Sept 2. Plain Temporal Affinity behaves the same way in its one seed: +0.006, of which +0.005 remains with the copy. So with boxes, only about +0.001 to +0.002 of the border gain needs the real second date.

## Ablation 3: point prompts, all scores

Test zone, three seeds for every method, change against Sept 2 alone.

### Random inner point

| Method | Overlap | Edge score | Shared edge, different species | Shared edge, same species | Spill into different species | Spill into same species |
| --- | --- | --- | --- | --- | --- | --- |
| Sept 2 alone (value) | 0.684 | 0.571 | 0.564 | 0.485 | 4.32% | 10.77% |
| Sept 28 alone | −0.088 | −0.185 | −0.188 | −0.179 | +1.89 | +4.33 |
| Late fusion | −0.011 | −0.051 | −0.064 | −0.067 | −0.71 | −0.54 |
| Average | −0.009 | −0.022 | −0.018 | −0.030 | −0.41 | +1.30 |
| Difference | +0.002 | +0.002 | +0.013 | +0.001 | +0.24 | +1.99 |
| Join | +0.006 | +0.006 | +0.015 | +0.001 | −0.49 | +1.56 |
| Attention | +0.005 [+0.003, +0.006] | +0.004 [+0.002, +0.006] | +0.007 [+0.004, +0.010] | +0.002 | −0.34 | +0.24 |
| Temporal Affinity | +0.008 [+0.005, +0.011] | +0.009 [+0.006, +0.012] | +0.024 [+0.021, +0.028] | +0.006 | −0.34 | +2.20 |
| Temporal Affinity + teaching | +0.007 [+0.005, +0.010] | +0.008 [+0.005, +0.011] | +0.014 [+0.010, +0.018] | +0.004 | −0.55 | +1.81 |
| Temporal Affinity, multi-scale | +0.007 [+0.005, +0.010] | +0.010 [+0.007, +0.012] | +0.017 [+0.013, +0.021] | +0.004 | −0.63 | +1.41 |

### Centre point

| Method | Overlap | Edge score | Shared edge, different species | Shared edge, same species | Spill into different species | Spill into same species |
| --- | --- | --- | --- | --- | --- | --- |
| Sept 2 alone (value) | 0.706 | 0.590 | 0.580 | 0.501 | 3.43% | 10.20% |
| Sept 28 alone | −0.084 | −0.182 | −0.188 | −0.176 | +2.05 | +4.15 |
| Late fusion | −0.006 | −0.044 | −0.060 | −0.062 | −0.53 | −0.58 |
| Average | −0.008 | −0.021 | −0.017 | −0.029 | −0.08 | +1.36 |
| Difference | +0.000 | +0.001 | +0.012 | +0.000 | +0.29 | +2.24 |
| Join | +0.005 | +0.006 | +0.012 | +0.002 | −0.30 | +1.30 |
| Attention | +0.004 [+0.003, +0.005] | +0.005 [+0.003, +0.006] | +0.008 [+0.005, +0.011] | +0.002 | −0.37 | +0.47 |
| Temporal Affinity | +0.003 [−0.000, +0.007] | +0.005 [+0.002, +0.009] | +0.019 [+0.015, +0.024] | +0.002 | −0.23 | +2.08 |
| Temporal Affinity + teaching | +0.004 [+0.002, +0.007] | +0.006 [+0.003, +0.009] | +0.011 [+0.007, +0.016] | +0.002 | −0.32 | +1.50 |
| Temporal Affinity, multi-scale | +0.005 [+0.002, +0.007] | +0.008 [+0.005, +0.011] | +0.014 [+0.009, +0.019] | +0.001 | −0.40 | +1.25 |

### Temporal Affinity against attention, same crowns

| Comparison | Overlap | Edge score |
| --- | --- | --- |
| Random inner point: Temporal Affinity | +0.003 [+0.000, +0.007] | +0.005 [+0.002, +0.008] |
| Random inner point: + teaching | +0.002 [+0.000, +0.005] | +0.004 [+0.002, +0.007] |
| Random inner point: multi-scale | +0.003 [+0.001, +0.005] | +0.006 [+0.004, +0.008] |
| Centre point: Temporal Affinity | −0.001 [−0.003, +0.002] | +0.001 [−0.002, +0.004] |
| Centre point: multi-scale | +0.001 [−0.001, +0.002] | +0.004 [+0.001, +0.006] |

### Copy test: Sept 28 replaced by a copy of Sept 2

The trained model is scored again with the second date replaced by a copy of the first, so it receives no new information. Overlap, change against Sept 2 alone:

| Method | Centre point | Random inner point |
| --- | --- | --- |
| Attention | −0.002 | −0.000 |
| Join | +0.000 | +0.001 |
| Difference | −0.002 | −0.008 |
| Temporal Affinity | −0.040 | −0.035 |
| Temporal Affinity + teaching | −0.033 | −0.028 |
| Temporal Affinity, multi-scale | −0.024 | −0.018 |

## Ablation 4: point prompts, fusion on the 0.2 m grid

**What changed.** The image and the labels are the same. SAM's encoder produces three feature grids per tile: 64 × 64 (0.8 m per cell), 128 × 128 (0.4 m) and 256 × 256 (0.2 m). In ablations 1 to 3 the two dates are combined on the 0.8 m grid. Here they are combined on the 0.2 m grid *instead*, and the 0.8 m and 0.4 m grids come from Sept 2 alone. This makes the comparison "0.8 m only" against "0.2 m only".

- **Methods:** average, join, difference, attention, Temporal Affinity, Temporal Affinity + teaching. The multi-scale version is left out because it has no 0.2 m only form.
- **Seeds:** three per method (18 runs). Point prompts, same training settings and same point rule as ablation 3.
- **Temporal Affinity neighbours:** still 1 and 2 cells away, which is 0.2 to 0.4 m here against 0.8 to 1.6 m on the coarse grid. The teaching loss acts on the 0.2 m grid.
- **Size of the fusion block:** the 0.2 m features have 32 channels against 256 on the 0.8 m grid, so the block is much smaller (about 9 thousand trainable values against about 150 thousand).
- **Reference:** the same Sept 2 alone point models as in ablation 3.

### Whole-crown scores, random inner point

Test zone, three seeds, change against Sept 2 alone (overlap 0.684, edge score 0.571). The last column compares the two grids for the same method on the same crowns.

| Method | Overlap, 0.8 m grid | Overlap, 0.2 m grid | Edge score, 0.8 m grid | Edge score, 0.2 m grid | Overlap, 0.2 m against 0.8 m |
| --- | --- | --- | --- | --- | --- |
| Average | −0.009 | 0.000 [−0.001, +0.001] | −0.022 | −0.001 | +0.009 [+0.005, +0.012] |
| Difference | +0.002 | +0.001 [+0.000, +0.002] | +0.002 | +0.001 | −0.001 [−0.003, +0.002] |
| Join | +0.006 | +0.002 [+0.001, +0.004] | +0.006 | +0.003 | −0.004 [−0.007, −0.002] |
| Attention | +0.005 | +0.002 [+0.001, +0.002] | +0.004 | +0.001 | −0.003 [−0.005, −0.001] |
| Temporal Affinity | +0.008 | +0.001 [−0.000, +0.002] | +0.009 | +0.000 | −0.007 [−0.010, −0.004] |
| Temporal Affinity + teaching | +0.007 | +0.001 [+0.000, +0.002] | +0.008 | +0.001 | −0.006 [−0.009, −0.003] |

The centre point gives the same picture: on the 0.2 m grid every method is within 0.001 overlap of Sept 2 alone.

### Touching-crown scores, random inner point, 0.2 m grid

Test zone, three seeds, change against Sept 2 alone (values: 0.564, 0.485, 4.32%, 10.77%).

| Method | Shared edge, different species | Shared edge, same species | Spill into different species | Spill into same species |
| --- | --- | --- | --- | --- |
| Average | −0.002 [−0.004, −0.000] | −0.003 | −0.10 | +0.27 |
| Difference | 0.000 [−0.002, +0.002] | 0.000 | −0.18 | −0.20 |
| Join | +0.007 [+0.005, +0.009] | +0.002 | −0.13 | −0.04 |
| Attention | +0.002 [+0.000, +0.004] | +0.002 | −0.10 | −0.09 |
| Temporal Affinity | +0.004 [+0.002, +0.006] | 0.000 | −0.02 | +0.08 |
| Temporal Affinity + teaching | +0.005 [+0.003, +0.006] | 0.000 | +0.13 | +0.50 |

For comparison, on the 0.8 m grid the shared edge gain at different-species borders was +0.024 for Temporal Affinity, +0.015 for join and +0.007 for attention, and spill into same-species neighbours rose by 1.3 to 2.2 points for every method except attention.

### Copy test on the 0.2 m grid

Random inner point, change against Sept 2 alone, with the real Sept 28 and with a copy of Sept 2 in its place.

| Method | Overlap, real Sept 28 | Overlap, copy | Shared edge different species, real Sept 28 | Shared edge different species, copy |
| --- | --- | --- | --- | --- |
| Average | 0.000 | +0.001 | −0.002 | +0.001 |
| Difference | +0.001 | +0.001 | 0.000 | −0.003 |
| Join | +0.002 | +0.003 | +0.007 | +0.006 |
| Attention | +0.002 | +0.001 | +0.002 | +0.003 |
| Temporal Affinity | +0.001 | −0.002 | +0.004 | −0.012 |
| Temporal Affinity + teaching | +0.001 | +0.001 | +0.005 | +0.006 |

Join, attention and Temporal Affinity + teaching keep their small gains without the real Sept 28. Only plain Temporal Affinity loses its gain with the copy.

## Findings and evidence

**1. With box prompts, the second date adds almost nothing, on any score.**
- Every learned method is within 0.003 overlap of Sept 2 alone (ablation 1).
- Scoring only the borders between touching crowns does not reveal a hidden effect: the largest gain is +0.008 (attention), plain Temporal Affinity gains +0.006 at different-species borders, and most of both gains remains when Sept 28 is replaced by a copy of Sept 2 (ablation 2).

**2. Simple combining hurts.**
- Average, late fusion and Sept 28 alone are below Sept 2 alone in every table.
- Sept 28 is much the weaker date by itself (edge score −0.18).

**3. A weaker prompt roughly doubles the gains and changes the ranking.**
- Attention: +0.002 overlap with boxes, +0.005 with a random inner point.
- Temporal Affinity: +0.001 with boxes, +0.008 with a random inner point, and ahead of attention on the same crowns (overlap +0.003, edge score +0.005).
- With the centre point the lead over attention is only clear for the multi-scale version on the edge score.

**4. The gain concentrates at borders between different species.**
- Temporal Affinity gains +0.024 on the shared edge score there, three times its whole-crown gain, against +0.006 at same-species borders.
- Join and difference show the same split (+0.015 and +0.013 against +0.001), so this is a property of using the second date, not only of Temporal Affinity.
- Attention shows it least (+0.007 against +0.002).

**5. Methods built on change have a cost at same-species borders.**
- Temporal Affinity raises spill into same-species neighbours by 2.2 points (10.8% to 13.0%). Difference and join raise it by 2.0 and 1.6.
- Attention raises it by 0.2.
- Spill into different-species neighbours falls slightly for all of them except difference (by 0.3 to 0.6 points).
- A possible reading: crowns that changed alike between the dates are pulled together. That helps where neighbours are different species and hurts where they are the same.

**6. With point prompts, the gains depend on the real Sept 28.**
- With a copy of Sept 2 in its place, attention and join fall back to the level of Sept 2 alone.
- Temporal Affinity falls well below it (−0.035), and its predictions spread into neighbours (spill into different-species neighbours 4.0% to 10.2%).

**7. The effect of the second date comes from the 0.8 m grid, not the 0.2 m grid.**
- With fusion on the 0.2 m grid only, no method is more than 0.002 overlap above Sept 2 alone, and Temporal Affinity is 0.007 overlap below its own 0.8 m version on the same crowns [−0.010, −0.004] (ablation 4).
- The gain at different-species borders shrinks from +0.024 to +0.004 for Temporal Affinity and from +0.015 to +0.007 for join.
- The cost at same-species borders disappears as well: spill into same-species neighbours moves by 0.5 points at most, against 1.3 to 2.2 on the 0.8 m grid. Benefit and cost go away together, which fits finding 5's reading that they come from one mechanism.
- For join, attention and Temporal Affinity + teaching, the remaining gain is unchanged when Sept 28 is replaced by a copy of Sept 2, so it is not second-date information. A likely source is the few extra trainable values.
- Average is the exception in the other direction: it no longer hurts (0.000 against −0.009), because averaging the fine grid leaves the 0.8 m map of Sept 2 untouched.
- A possible reading: the second date matters where the model decides which area belongs to the clicked tree (the 0.8 m map), not where it sharpens the outline (the 0.2 m grid).

## Limits

- **The 0.2 m comparison is not like for like in three ways.** The fusion block is much smaller on the 0.2 m grid; Temporal Affinity looks only 0.2 to 0.4 m away there against 0.8 to 1.6 m on the coarse grid; and the 0.2 m features enter the decoder late, after the main decision about the mask is made. So ablation 4 shows that this 0.2 m only design does not use the second date, not that fine-scale information from the second date is useless. Fusion on both grids together is untested for every method except multi-scale Temporal Affinity (0.8 m and 0.4 m).

- **Small effects.** All whole-crown gains are under 0.01. The clearest effect, +0.024, is on one focused score.
- **The copy test overstates Temporal Affinity's dependence.** A copy means "no change anywhere", which the model never saw in training. The drop shows that it relies on the second date; it does not measure how much the second date helps.
- **An unexplained result on the shared edge score.** With the copy, Temporal Affinity's shared edge score at different-species borders rises further (0.588 to 0.600) while spill more than doubles. The rise is in the recall part (0.578 to 0.603). The score only looks at edges near the shared border, so it does not see a prediction that runs far past it. The shared edge score therefore has to be read together with spill, and finding 4 is a pattern, not yet proof that Sept 28 information causes it.
- **Scores chosen after seeing results.** We tried several scores. The main score for the next round should be fixed before running it.
- **Seeds.** Ablations 1 and 2 are one seed except Sept 2 alone and attention. Differences of 0.002 or less between one-seed rows should not be read.
- **One site and one pair of dates.** Sept 2 to Sept 28, early autumn, Quebec.
- **Point rule.** The point rule here is Desmond's. If Jing's point runs use a different rule, the numbers are not directly comparable.

## Proposed next steps

1. **Decide whether to follow up on the 0.2 m grid** (ablation 4 is done). Two candidates, for the best two methods only, about two hours each:
   - fusion on the 0.8 m and 0.2 m grids together;
   - a wider neighbour distance for Temporal Affinity on the 0.2 m grid (4 and 8 cells, which is 0.8 to 1.6 m, the same reach as on the coarse grid).
2. **Fix the main score** before any further runs. Suggestion: shared edge score at different-species borders together with spill, with whole-crown overlap and edge score reported beside them.
3. **Break finding 4 down by species pair** (for example conifer against deciduous). If the gain is largest where autumn timing differs most, that supports the mechanism.
4. **Add seeds to the one-seed box rows** if the box results stay in the paper.
5. **Fully automatic prompting, one date against two**, with the models already trained. This is the case with the weakest prompt and has not been tested.

## Where the numbers come from

On Desmond's laptop, `D:\QuebecTrees\results\`:
- `points_report.txt`: point runs, per seed.
- `boundary_scoring_points\points_boundary_report_test.txt`: point runs, touching-crown scores and copy test.
- `points_fine_report.txt`: 0.2 m grid runs, whole-crown scores against Sept 2 alone and against the 0.8 m grid.
- `boundary_scoring_points\points_boundary_report_PF_test.txt`: 0.2 m grid runs, touching-crown scores and copy test.
- `boundary_scoring\report_test.txt` and `seeds_report_test.txt`: box runs, touching-crown scores and seeds.
