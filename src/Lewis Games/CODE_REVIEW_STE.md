# Lewis games: Code review in Simplified Technical English

SG 1 and SG 2 operate with the standard settings. The code cannot do all the tests in the [paper](../../M_and_L.tex). The code does not include SG 2.5.

The numbers below agree with the item numbers in the [full review](CODE_REVIEW.md). The instructions specify proposed changes. They do not describe completed changes.

**First action:** Keep a copy of the original settings and results. Use different output directories for the original code and the changed code.

## 1. High priority: Make stimulus generalization adjustable

[agents.py](agents.py), lines 24–33, 94–114 and 187–208

**Problem.** Stimulus generalization distributes part of a reward to adjacent states or actions. The sender always uses the same distribution. The receiver does not use stimulus generalization.

The paper specifies receiver generalization for half of the 6,000 runs. The short tests also need different sender settings.

**Changes**

1. Add separate controls for the sender and the receiver.
2. For each agent, specify the number of adjacent positions that get part of the reward.
3. Specify the fraction of the reward for each distance.
4. Get the original settings for the 50-step tests from the experiment records.
5. For the 6,000 runs, keep sender generalization on.
6. Set receiver generalization to on for 3,000 runs and off for 3,000 runs.
7. Record both settings for each run.

**Test.** Give the receiver a reward of 1. With generalization off, only the selected action must get the reward. With generalization on, the adjacent actions must also get the specified fractions.

## 2. High priority: Check the effect of a positive reward

[agents.py](agents.py), lines 12–17, 75–82 and 170–179

**Problem.** The code uses a function to convert each total reward to a selection weight. An increase in the reward can cause a decrease in the weight.

| Total reward | Selection weight |
|---:|---:|
| 0.75 | 16 |
| 0.99 | Approximately 10,000 |
| 1.00 | 4 |

A larger reward can thus make the agent less likely to repeat a selection.

**Changes**

1. Check the intended equation against the original experiment records.
2. If only negative rewards require the reciprocal formula, change the condition from `value < 1` to `value < 0`.
3. For zero and positive values, use `(value + 1)**2` with this rule.
4. Compare the two rules with the same random seeds.
5. Keep the results for each rule separate.

**Test.** For the proposed rule, check the weights immediately below and above 0 and 1. An increase in reward must not decrease the weight.

## 3. High priority: Specify how to count silence

[signaling_game.py](signaling_game.py), lines 332–375

**Problem.** A null signal indicates silence. Silence at an end of the state range does not, by itself, indicate vagueness.

The code counts null signals from the start of each run. These counts include early selections before the agents learn a strategy. Only 31 available CSV files have the specified state count, duration and reward slopes.

**Changes**

1. Get the original rule for the minimum probability of silence.
2. Specify when to measure the strategy and how to check that it is stable.
3. Record silence at either end of the state range.
4. Separately, record silence between two regions that use different signals.
5. Keep both results if both conditions occur in one run.
6. Record runs with neither condition and runs without a stable strategy.
7. Give the count and the total number of runs for each percentage.

**Test.** Use the strategies in Figures 3 and 4. Only Figure 3 must give a positive result for silence between different signals. Both strategies must give an expected payoff of 0.4.

## 4. High priority for SG 2.5 only: Add a cost for silence

[signaling_game.py](signaling_game.py), lines 10–26, 146–184 and 288–291. [agents.py](agents.py), lines 193–195.

**Problem.** SG 2 has no cost for silence. In SG 2.5, both agents pay a cost. The paper gives an analysis of SG 2.5, not a simulation result.

The code uses −1 to indicate no action. In Python, index −1 also selects the last item. A negative reward alone would change a real receiver action.

**Changes**

1. Add a cost parameter with a default value of zero.
2. For a null signal, give each agent a payoff equal to the negative cost.
3. Do not change the receiver's action weights for a null signal.
4. Specify how the sender learns from the cost.
5. Include the cost in the expected payoff and the optimum payoff.

**Test.** Set the cost to 0.1. If the sender always selects silence, the expected payoff must be −0.1. The receiver's weights must not change. With zero cost, the results must agree with SG 2.

## 5. Medium priority: Save the strategy after the last update

[signaling_game.py](signaling_game.py), lines 264–375. [display.py](display.py), lines 17–20 and 97–162.

**Problem.** The code saves a strategy before it applies the reward. For 50 steps and a record interval of 20, the last record includes only 39 updates.

With the default interval, the display function can get an empty list. A missing output directory can also stop the program before it saves the CSV file.

**Changes**

1. Calculate the final probabilities after the last update.
2. Save these probabilities independently of the display interval.
3. Permit a run without a graph.
4. If the program makes a graph, check the record interval before the run.
5. Make the output directory before the first file operation.
6. Start each independent run with an empty history.
7. Make the CSV columns agree with the number of signals.

**Test.** Run 50 steps with a record interval of 20. Compare the saved probabilities with the probabilities after update 50. Repeat the test without a graph in an empty directory.

## 6. Medium priority: Use the same calculation for each comparison

[signaling_game.py](signaling_game.py), lines 146–241. [display.py](display.py), lines 34–42. [agents.py](agents.py), lines 116–129 and 210–223.

**Problem.** The graph and the reference value use different information calculations. The printed probabilities also differ from the probabilities that the agents use.

**Changes**

1. Use the actual selection probabilities for the printed results.
2. Use the same information equation for the measured value and the reference value.
3. Specify if the information calculation includes silence.
4. Exclude terms with zero probability before division or a logarithm.
5. Use the specified state probabilities to calculate the expected payoff.
6. For unequal group sizes, compare the total capacity of all signal groups with the number of states.

**Test.** Use two equally probable signals with separate state groups and no silence. The measured information and the reference value must both equal ln(2). For the 19-state example in the full review, the optimum payoff must be 8/19.

## 7. Medium priority: Make each run repeatable

[signaling_game.py](signaling_game.py), lines 91, 126–132 and 358–365. [agents.py](agents.py), lines 79–84 and 174–179. [display.py](display.py), lines 1–6 and 79–85.

**Problem.** The seed controls the states but not the signals or actions. Different runs can also use the same file name. A new file can replace an earlier result.

**Changes**

1. Use a recorded random seed for all random selections.
2. Give each run a different identifier and directory.
3. Save the settings and software versions with the results.
4. For automatic tests, disable interactive displays and debugger stops.
5. If an error occurs, record the run identifier, step and cause.

**Test.** Repeat a run with the same settings and seed. The states, signals, actions and rewards must agree at each step. Make sure that both sets of files remain available.
