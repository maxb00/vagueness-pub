# Code review: Lewis signaling games (SG 1, SG 2 and SG 2.5)

**Decision: the basic SG 1 and SG 2 games run; the complete experimental design cannot be reproduced from this snapshot.** SG 2.5 is an analytical extension in the paper, not an implemented treatment. This review concerns the supplied version, not which historical version produced the manuscript. Locations below use one-based lines.

## Coverage and evidence

| [Manuscript](../../M_and_L.tex) | Implementation and verdict |
|---|---|
| SG 1, lines 219–250 | [SignalingGame](signaling_game.py), lines 72–111, 243–291, with equal state/action counts, uniform prior and `null_signal=False`. The receiver chooses from the message alone. Zero-based indices preserve distances. The shared reward is exactly c − d·abs(state − action), including losses. **Implemented.** |
| SG 2, lines 330–354, Figs. 3–4 | Set `null_signal=True`. [Sender and receiver](agents.py), lines 55–60, 82–87, 176–179, use an extra sender row and a −1 sentinel, not an extra receiver strategy. The reward is zero. Both updates add zero on silence. **Implemented** for the binary experiments. |
| SG 2.5, lines 434–465 | No ε parameter, costly abstention branch or matching benchmark. **Absent.** This does not invalidate an analytical result. |
| SG 2, lines 472–479 | The 20-state, 100,000-step, d = .20/.25/.30 conditions are expressible, **only with receiver generalization off**. No supplied batch or classification pipeline verifies the 6,000-run frequencies. |
| Short SG 1 and SG 2, line 510 | 100 states, 50 steps and lower d are possible. The archived **enhanced** generalization settings are not selectable. |

The cited O’Connor model and survey figures are background, not additional original experiments. The simulations sample learning trajectories; they do not prove the optimality theorems.

**Execution checks.** CPython 3.15.0, NumPy 2.5.5, Matplotlib 3.11.2, scikit-learn 1.10.0. Used temporary working directories, switched Matplotlib to Agg after import, and seeded both NumPy random sources. With a fresh object per trial, `SignalingGame(100, 2, 100, (1, .02), null)(50, 50)` produced a GIF for each Boolean value of `null`. A separate `SignalingGame(20, 2, 20, (1, .25), True)(100000, 100000)` completed and its CSV counts summed to 100,000. These are execution checks, not a replication of the reported rates. Both nine-state-per-signal policies in Figs. 3–4 scored **0.4** with their median actions, matching the code's optimum and the independent calculation 2 × (9 − .25 × 20) / 20. The different silence locations illustrate why utility alone cannot classify vagueness.

## Findings, in priority order

### 1. High — Half of the main design and the enhanced short-run treatments are unavailable

[agents.py](agents.py) lines 24–33, 94–114, 187–208; [signaling_game.py](signaling_game.py) lines 102–111. The sender always spreads signed reward to three neighbors on each side, with coefficients 1/2, 1/16 and 1/512. The receiver updates only the chosen action; its neighborhood loop is commented out. Changing d changes the reward, not its spread. The A–D notes under [simulations](simulations/) specify exponents scaled by .002, .015, .001 and .001 respectively, versus 1 in the active kernel. The notes alone do not establish the original radius or which settings were used for SG 1.

**Action and test:** Parameterize each agent's kernel, radius and enable flag; recover the historical settings and record them per run. Inject one unit reward at an interior state/action and check each offset, then repeat at the edge and with a loss. Receiver neighbors must change only in the enabled arm. Keep the sender enabled in both main arms.

### 2. High — More cumulative reward can sharply reduce choice probability

[agents.py](agents.py) lines 12–17, 75–82, 170–179. The reciprocal branch applies to *positive* weights below 1 as well as negative weights. Measured transformed weights for .5, .75, .99 and 1 were 4, 16, approximately 10,000 and 4. Against a zero-weight alternative, moving from .75 to 1 reduces selection probability from 16/17 to 4/5. Both increments are possible with d = .25. This affects both agents, not just plots. The paper mentions quadratic updating but does not specify this discontinuity.

**Action and test:** Confirm the intended equation before changing results. If the reciprocal is for losses only, branch at zero and use (1 + x)² for nonnegative x. Test positivity, monotonicity and continuity around 0 and 1; compare the original and corrected rules with matched seeds before interpreting frequencies.

### 3. High — No reproducible mapping from policies to the reported percentages

[signaling_game.py](signaling_game.py) lines 332–375. The CSV contains lifetime null counts and a sampled policy, not a run-level classification. There is no operational threshold for “near-absence,” requirement for different flanking signals, treatment of mixed edge/interior cases, convergence check or aggregation by arm. Counting any observed null includes initial exploration. Among all 157 supplied CSV files, only **31** matched 20 states, 100,000 total observations and the specified d values (10, 10, 11 respectively, before deduplication). These files do not identify the receiver arm. This neither verifies nor refutes the paper's percentages.

**Action and test:** Recover the original classifier, sampling window and experiment manifest. Record independent edge and interior flags, overlap, neither and nonconvergence, plus run ID, seed and treatment. Test Figs. 3 and 4, no silence, both locations, and silence between identical signals. Reconcile the reported rates with the raw numerators (160 and 5,808 if exact) over 6,000, not just the exported subset.

### 4. High for coverage — Costly silence cannot be added safely by changing the reward alone

[signaling_game.py](signaling_game.py) lines 10–26, 146–184, 288–291; [agents.py](agents.py) lines 100–114, 193–195. Silence returns zero and its expected payoff contribution is hard-coded to zero. Returning −ε alone would also update receiver cell [−1,−1], a real signal/action pair, even though no action occurred. The sender's −1, by contrast, correctly identifies its null row.

**Action and test:** Add an explicit abstention cost defaulting to zero, account for both agents' loss, skip receiver learning on silence and specify the sender's null learning rule. Include −ε times null probability in evaluation. Under the uniform assumptions the optimum is the SG 2 optimum with c replaced by c + ε, minus ε overall. Test all-null payoff −ε, unchanged receiver weights, ε = 0 parity and sufficiently expensive silence.

### 5. Medium — “Final” strategies omit learning and some valid calls fail after simulation

[signaling_game.py](signaling_game.py) lines 264–327, 354–375; [display.py](display.py) lines 17–20, 86–98, 114–127, 162. Snapshots precede the update. Even interval 1 omits the final reward; 50 steps at interval 20 export the policy after 39 updates. Counts still include all 50. Repeated calls also retain histories. I reproduced an IndexError with the default interval −1 and a FileNotFoundError with `make_gif=False` in a clean directory: the still-image writer runs before the CSV directory is created. Zero intervals divide by zero; intervals longer than the run leave no frame.

**Action and test:** Separate simulation from rendering. Compute final probabilities directly after learning without drawing another move. Validate intervals, create output parents first and define reset versus continuation. A one-step rewarded trial must export a nonuniform policy; test a nondividing interval and no rendering. Generate CSV fields from dimensions: the current fixed columns mislabel signal 3 as null for k > 2 and index a missing receiver row for k = 1.

### 6. Medium — Diagnostic curves are not comparable to their benchmarks

[signaling_game.py](signaling_game.py) lines 146–241; [display.py](display.py) lines 34–42, 115–122; [agents.py](agents.py) lines 19–22, 116–129, 210–223. The plotted “current” sums per-state maxima of posterior log terms rather than weighting every message by its marginal. For a perfect uniform two-block partition this yields 2 ln 2 against ln 2. The unused null posterior row is divided by zero (runtime warning reproduced); zeros can also yield 0 log 0. The print helpers use softmax rather than the actual transform. Expected payoff averages uniformly even when state sampling uses the normal prior. These are diagnostic issues, not changes to the default uniform reward draws.

**Action and test:** Use one probability implementation, explicitly define how silence contributes to information, mask zero masses and weight expected rewards by the chosen prior. Compare an uninformative policy, the two-block case and a hand-weighted nonuniform example. Restrict uniform benchmarks to their domain. For the nondivisible SG 2 extension, compare kB directly to n: at n = 19, k = 2, c = 1, d = .25, B = 9 equals floor(n/k), yet leaving one state silent earns 8/19 versus the code's 7.75/19.

### 7. Medium — A seed and output filename do not uniquely identify a run

[signaling_game.py](signaling_game.py) lines 91, 126–132, 249, 358–365; [agents.py](agents.py) lines 79–84, 174–179; [display.py](display.py) lines 1–6, 79–85. The seed setter controls states but not the global NumPy draws for signals and actions. The CSV name omits duration, prior and kernel, truncates c and opens for replacement. Shared frame names can collide across workers. Forced Tk and debugger fallbacks make unattended runs fragile.

**Action and test:** Pass seeded generators into both agents; save a versioned configuration and unique run directory, use a noninteractive backend for batches and raise contextual exceptions. Verify identical full histories for identical seeds and no overwrites across treatments. For scale, sample only the active column/row between snapshots and stream counts instead of retaining every dictionary. Verify equivalence before scaling to 600 million rounds.

**Release priority:** Recover the treatment definitions and historical scoring code first, resolve the propensity rule, then rerun the balanced design with archived policies. Keep any new SG 2.5 experiments separate from the paper's cost-free results.
