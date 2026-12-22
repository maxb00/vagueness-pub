# Code review: SG 3 — iterated learning

**Decision: all six binary learners can run, but the comparison pipeline is not ready to substantiate all the manuscript's claims.** The strict learner's growth pattern is reproducible. The strongest concerns are what utility measures, which runs survive aggregation, and how the interpolators and gap statistic treat boundaries. This is a review of the supplied snapshot, not a determination of which historical code generated a figure.

## Coverage

References are to [M_and_L.tex](../../M_and_L.tex), with one-based source lines. The library is [november_lib.py](november_lib.py).

| Paper | Path and verdict |
|---|---|
| SG 3, lines 550–565 | Library lines 47–96, 744–774. With `strat="random"` and enough eligible states, Python's sample draws distinct non-null pairs uniformly. Each learner becomes the next teacher; a fresh learner is created. The returned stack includes the initial teacher and a trailing untrained object, so the last trained player is at −2. Correct in the ordinary case. |
| Strict learner, Figs. 5–6, lines 576–633 | Lines 455–502. For ordered binary samples containing both signals the policy is exactly the two outer regions with a silent interior. Fig. 5's one-based samples 3, 7, 9, 12, 15, 19 leave states 10–11 silent. The probability representation differs. The library supports the full sweep; no supplied script aggregates the six trajectories and bands. |
| KNN, logistic regression and MLP, lines 642–657 | Lines 99–167, 509–621, 762–767. Five nearest votes, scikit-learn logistic regression, and a (3,3) LBFGS MLP are available. For two observed labels, confidence at or above T is accepted. [automate_nov_exp.py](automate_nov_exp.py) runs only the MLP; n = 100, k = 2, T = .8 is expressible. Naive Bayes is extra, not a required comparison. |
| Linear and sigmoid, lines 659–681 | Lines 271–452. **Discrete analogues**, not simulations on the continuous interval. The fixed-point calculations are analytical, not executable solvers. See findings 3–4. |
| Fig. 9, lines 686–694 | [vagueness_comp.py](vagueness_comp.py) attempts 100 runs per included cell at n = 1,000, o = 200, 100 generations. It writes final endpoints, not a time series. No corresponding plotter or results CSV supplied. The referenced PNG is missing and [PDF](../../M_and_L.pdf) page 22 shows a placeholder. |
| Fig. 10, lines 698–709 | [utility_comp.py](utility_comp.py) and [comparison.py](comparison.py) calculate and plot averages. The saved [chart](algorithm_comparison_gen2gen.png) is byte-identical to the manuscript's utility PNG. The input CSV is absent; the supplied plotter does not draw the displayed strict baseline. |

## Execution evidence

CPython 3.15.0, NumPy 2.5.5, scikit-learn 1.10.0, Matplotlib 3.11.2; Agg selected after import. These are new trials, not recovered seeds. No original data or source was edited. All six learners completed small smoke tests and one full-length trial each. I did not run the entire threshold-by-algorithm sweep.

**Figure 6 check.** With Python random seeded to 42 once before the ascending sweep, I ran 1,000 independent calls per sample size, 50 transitions each, n = 100, initial policy 50 ones then 50 twos. I counted zero entries in each trained policy. Every trajectory was nondecreasing and bounded by 100 − o. The endpoints agree visually with the published curves, not necessarily point-for-point. The last column counts runs with at least one sample missing a class, not necessarily permanent silence everywhere.

| o | Mean silent at 50 | Population SD | Runs with one-class sample |
|---:|---:|---:|---:|
| 5 | 94.996 | 0.063 | 884 |
| 10 | 89.822 | 0.461 | 692 |
| 15 | 84.537 | 0.865 | 450 |
| 20 | 79.172 | 1.132 | 213 |
| 25 | 73.570 | 1.311 | 53 |
| 30 | 67.441 | 1.868 | 6 |

**Comparison check.** Reset Python random to 42 before each call below, substituting each class for `learner`. The strict learner ignores T. Same initial seed does not imply identical later samples because eligible sets differ.

```python
import random
import numpy as np
import november_lib as lib

random.seed(42)
players = lib.run_game(np.repeat([1, 2], 500), 2, 1000, 100, 200,
                       .8, player=learner)[:-1]
utility = np.mean(lib.generation_utility(players))
agreement = np.mean([np.mean(a.policy == b.policy)
                     for a, b in zip(players, players[1:])])
silent = np.count_nonzero(players[-1].policy == 0)
```

| Learner | Code utility | Exact agreement incl. silence | Final silent states | Script's endpoint distance |
|---|---:|---:|---:|---:|
| Strict | .845555 | .99479 | 521 | 522 |
| Linear | .99113 | .99484 | 12 | 13 |
| Sigmoid | .99490 | .99487 | 3 | 4 |
| Logistic | .995255 | .99590 | 5 | 6 |
| MLP | .97401 | .98728 | 32 | 33 |
| KNN | .99107 | .99176 | 9 | 10 |

The strict distance is calculated for comparison; the vagueness script itself omits strict. These single trajectories illustrate the estimands, **not** a statistical ranking.

## Findings, in priority order

### 1. High — The utility comparison rewards speaking as well as agreement

Library lines 170–185, 703–722; utility script lines 23–31, 52–57. The learner's silence earns .5 **before** checking equality. A matching non-null earns 1, a non-null against teacher silence earns 0, and even identical all-null policies score .5. This asymmetric payoff is possible by design, but it is not simple alignment. If the strict learner retains all prior silence and loses more labels, its score is exactly 1 − .5 × its current silent fraction. Exact agreement instead penalizes only newly lost labels. Thus a large stable shared gap depresses utility even with no behavioral change.

In a separate 100-run strict check (same dimensions, continuing the seeded stream after the Fig. 6 sweep), mean code utility was **.85125605**, versus **.9949289** exact agreement. This is consistent with the plotted strict baseline near .85. Exact agreement can itself reward shared collapse; neither measure alone establishes communicative superiority.

**Action and test:** State the payoff table and rationale in the paper. Report coverage, exact agreement, and accuracy conditional on both signaling alongside utility. Test every teacher/learner pair in {0,1,2}² and identical partially silent policies. Reassess the comparative claim across repeated runs, not just the illustrative trials. For the secondary ground comparison omit the initial teacher's automatic self-match if the intent is to score learners only.

### 2. High — Comparisons condition on survival without preserving the denominator

Vagueness script lines 23–50; utility script lines 23–57; comparison lines 4–23. A ValueError anywhere in a non-strict run is treated as possible extinction, and a final policy lacking two labels is dropped even if earlier generations were valid. The strict baseline is not filtered this way. There are 100 **attempts**, not necessarily 100 observations. Surviving means can conceal precisely the failures relevant to the collapse hypothesis. A final gap alone also cannot distinguish a stationary trajectory from growth or recovery.

**Action and test:** Keep one record per attempt with seed, status, first failure generation, effective sample count, label counts, and per-generation metrics. Catch only explicitly defined model outcomes; propagate unexpected errors. Report attempted, completed and surviving counts, uncertainty and conditional versus unconditional summaries. Inject one extinction and one invalid-input error; verify neither silently disappears. Replot trajectories before claiming stability over time. The missing CSV prevents estimating historical bias.

### 3. High — The sigmoid is shifted and does not always define a distribution

Library lines 389–452 versus paper line 679. Both branches use integer half-distance rather than the arithmetic midpoint. With zero-based samples (1,1), (4,2), the center becomes 3 instead of 2.5. At T = .8 the code returned [1,1,1,0,2,2]; the paper's centered sigmoid gives maximum confidence about .7914 at both 2 and 3, so both should be silent. Separately, one class is clamped to 1 at a sample while the other retains a positive tail. At state 4 the measured vector was about [.06497,1], not a probability distribution.

**Action and test:** Use a real midpoint, compute one probability and its complement, and define the cap consistently outside the sampled interval. Check row sums, reflection symmetry, odd/even spacing and thresholds near .98 and 1. Compare discrete counts to continuous lengths with a stated rounding convention, not exact equality.

### 4. High — Linear threshold equality depends on absolute position

Library lines 299–327. The slope/intercept form subtracts nearly equal floating-point quantities. For samples at 0 and 5, the inner neighbors at 1 and 4 both signal at T = .8. Translating the samples to 1 and 6 produced .7999999999999999 and .7999999999999998 at 2 and 5; both abstained. This changes the data available to the next generation. The binary SG 3 definition explicitly accepts equality (lines 560–561), unlike the strict wording of the continuous illustration.

**Action and test:** Compute each confidence from integer distances divided by the span, or compare rational thresholds by cross-multiplication. Test translated and reflected copies at .6, .8 and 1. Declare which equality convention the discrete experiments use.

### 5. High — Sparse or exhausted samples produce incompatible learner behavior

Library lines 47–96, 141–151, 278–320, 392–440, 458–501, 514–519, 566–621. A legitimate random draw need not contain both labels. On six states with only (3,2) and (5,2), T = .8, linear returned all **1** with [1,1] at state 0, sigmoid produced a NaN, logistic raised ValueError, and the MLP returned all **1** despite its sole class being 2. Missing bounds remain infinite and scikit-learn probability positions are assumed to be label minus one. Strict instead drops the absent class, leaving silence at an edge rather than between two signals. This matters frequently for Fig. 6 at small o; its U(g) counts all silence, not necessarily an interior region.

When fewer than o eligible states remain, polling returns fewer examples. With no eligible states it fabricates every state labeled zero (six examples for a request of two). KNN then indexes label zero as −1, potentially reviving the last signal. Neither fallback implements o distinct non-null observations.

**Action and test:** Specify separate outcomes for missing class, insufficient support and no support. Handle these before fitting; do not silently resample until both classes appear, which changes the sampling law. Use classifier class labels when decoding valid fits. Test both one-class directions, exactly o eligible states, o−1 and all null. Check finite normalized probabilities, no invented labels and explicit extinction accounting.

### 6. High for Fig. 9 — Endpoint distance is not the number of silent states

Library lines 725–741; vagueness script lines 36–50. The function returns the last 1 and first 2, both **signaling** states. Subtracting yields 1 for [1,2] and 3 for [1,0,0,2], versus 0 and 2 silent states. In the table above every distance exceeds the discrete count by one. It can even be negative for interleaving labels. Endpoint distance is defensible as a separately named length, but it does not equal U(g). Without the missing plotter I cannot tell whether a later correction was applied.

**Action and test:** For ordered convex binary policies subtract one after validating order. More generally count null runs flanked by different non-null labels and report total, edge and interior silence separately. Test adjacent labels, two silent states, edge-only silence, a lost class and [1,2,1]. Retain both the length and count if comparing with continuous theory.

### 7. Medium — Threshold coverage and strict probability outputs need qualification

Library lines 106–114, 129–167, 494–502, 762–765; both comparison drivers lines 5–11 and their KNN skip conditions. Five-vote KNN correctly uses vote fractions on valid samples, but rejects T ≤ .6. At .55 or .6 every binary majority qualifies, a valid zero-abstention control, not an invalid game. Other learners include .50, outside the main T > .5 rule. Strict's silent prediction vector is [0,0], not the stated [.5,.5]; this affects displayed beliefs, not its correct two-class policy for T > .5.

**Action and test:** Support the valid lower thresholds, identify .50 as a separate tie control, document K and distance-tie handling and return normalized strict beliefs. Test 3/5 and 4/5 exactly at and just above their thresholds. Do not interpret omitted points as observed outcomes.

### 8. Medium — The saved figures cannot be regenerated faithfully by the current plotting path

Library lines 249–255, 368–373, 541–547; automation lines 37–56, 87–92; comparison lines 20–38. Curves use 1…n while observations use 0…n−1, shifting ticks left and sometimes hiding the first. The automation loop excludes the last trained generation. The current MLP plot uses colored markers rather than Fig. 7's gray ticks. Strict has only one threshold (1.0); a markerless line with one finite point cannot produce the horizontal baseline visible in Fig. 10.

**Action and test:** Apply the same coordinate conversion to curves and samples, include the last generation, and explicitly plot the strict mean as a horizontal reference. Archive the plotting scripts, figure inputs and selected generation. Test first/last samples, a one-generation run and a single strict point. Restore Fig. 9 from verified data, not an inferred image.

### 9. Medium — Experiment configuration is not self-contained

Automation lines 9–59; library lines 19–25, 47–96, 566–581; comparison drivers lines 13–21. The CLI hard-codes MLP; its “uniform” mode balances by label rather than drawing uniformly over eligible states. Use “random” for the paper. Integer division can create extra labels (five states and two signals give [1,1,2,2,3]); the reported even designs are unaffected. Python sampling is unseeded in the drivers; fixing MLP's seed does not fix samples. Warnings from fitting are suppressed, and importing the sweep scripts starts work and truncates fixed CSV paths.

**Action and test:** Centralize initialization and execution, split states into exactly k nonempty contiguous blocks, validate inputs, expose learner and sampling choices, use guarded entry points, pin versions and log seeds and convergence warnings. Write run-specific outputs and checkpoint results. Verify repeatability from a clean directory. Batch classifier predictions and avoid sorting all samples per query for KNN after parity tests.

## Separate manuscript check

Line 672's threshold for x* = n − o is inverted. Substitution in line 671 gives 1 − T = 1/(n − o + 2), hence **T = (n − o + 1)/(n − o + 2)**, not a value above 1. This is algebra in the continuous approximation, not a bug in a solver. The illustrative linear and sigmoid values at n = 1,000, o = 200, T = .8 are consistent with their respective formulas (about 14.78 and 5.28).

**Release priority:** Define the metrics and missing-class outcomes, correct and test the boundary calculations, then run a seeded sweep that retains all attempts and regenerate Figs. 9–10 with uncertainty. Preserve the historical scoring rule as a labeled comparator.
