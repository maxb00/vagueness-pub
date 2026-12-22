# Generational games: Code review in Simplified Technical English

All six learners can operate in SG 3. The tests with the strict learner gave the growth pattern in Figure 6 of the [paper](../../M_and_L.tex). The comparisons in Figures 9 and 10 need more checks.

The numbers below agree with the item numbers in the [full review](CODE_REVIEW.md). The instructions specify proposed changes. They do not describe completed changes.

A **null signal** indicates silence. The code uses 0 for silence and 1 or 2 for a signal. The **threshold** is the minimum confidence necessary to send a signal.

## 1. High priority: Give separate results for utility and agreement

[november_lib.py](november_lib.py), lines 170–185 and 703–722. [utility_comp.py](utility_comp.py), lines 23–31 and 52–57.

**Problem.** Utility is a score. Agreement is the fraction of states in which the learner and the teacher make the same selection.

| Teacher | Learner | Utility | Agreement |
|---|---|---:|---:|
| Signal 1 | Signal 1 | 1 | 1 |
| Signal 1 | Signal 2 | 0 | 0 |
| Signal 1 | Silence | 0.5 | 0 |
| Silence | Signal 1 | 0 | 0 |
| Silence | Silence | 0.5 | 1 |

The same rules apply if the signal numbers change places. In 100 tests, the strict learner had a mean utility of 0.851 and a mean agreement of 0.995.

The two scores answer different questions. Two agents can agree in all states and never send a signal.

**Changes**

1. Keep the original utility score for comparison with Figure 10.
2. Specify the score for each combination in the paper.
3. Calculate exact agreement separately.
4. Give the fraction of states in which each agent sends a signal.
5. Calculate agreement for the states in which both agents send a signal.
6. If there are no such states, mark this last result as not applicable.
7. For comparisons with the initial teacher, exclude the teacher's comparison with itself.

**Test.** Give both agents the same strategy with silence in half of the states. Agreement must be 1. The original utility must be 0.75.

## 2. High priority: Keep a record of each run

[vagueness_comp.py](vagueness_comp.py), lines 23–50. [utility_comp.py](utility_comp.py), lines 23–57. [comparison.py](comparison.py), lines 4–23.

**Problem.** The program omits some runs after an error or the loss of a signal. It does not apply the same test to the strict learner. Thus, 100 starts do not necessarily give 100 results.

A final measurement cannot show if the region of silence was stable during the run.

**Changes**

1. Give each run an identifier before the first generation.
2. Record the seed, learner, threshold and sample size.
3. Record the number of states for each signal and for silence at each generation.
4. If a run stops, record the generation and the cause.
5. Do not classify all Python `ValueError` exceptions as loss of a signal.
6. Give separate counts for starts, completed runs and runs that retain both signals.
7. Identify the runs that contribute to each mean.
8. Show the change in silence with time for each learner.

**Test.** Include one run that loses a signal and one run with incorrect input. Make sure that the results show both runs and the correct cause for each.

## 3. High priority: Put the sigmoid curve at the correct midpoint

[november_lib.py](november_lib.py), lines 389–452

**Problem.** The code uses integer division to calculate half the distance between two samples. For positions 1 and 4, the code puts the midpoint at 3 instead of 2.5.

The code also calculates the two probabilities separately. At position 4, the test gave approximately 0.065 and 1. Their sum is more than 1.

**Changes**

1. Calculate the midpoint with `(left + right) / 2`.
2. Calculate the probability of signal 1.
3. Subtract this probability from 1 to get the probability of signal 2.
4. Specify the probabilities at the sample positions and outside the interval.
5. Apply the same limit to the size of the gap as in the paper.

**Test.** Use positions 0 to 5. Put signal 1 at position 1 and signal 2 at position 4. Set the threshold to 0.8.

The result must be `[1, 1, 0, 0, 2, 2]`. The sum of the two probabilities must be 1 at each position.

## 4. High priority: Prevent rounding errors at the linear threshold

[november_lib.py](november_lib.py), lines 299–327

**Problem.** A calculated confidence of 0.8 can become 0.7999999999999999. The learner then selects silence instead of a signal. The next learner cannot get a sample from that state.

**Changes**

1. Calculate each probability directly from the distances between the state and the samples.
2. For discrete SG 3, send the signal if the confidence equals or exceeds the threshold.
3. Use the same rule at both ends of the interval.

**Test.** Set the threshold to 0.8. Use samples at positions 0 and 5. The learner must send signals at positions 1 and 4.

Move both samples one position to the right. The learner must now send the same signals at positions 2 and 5.

## 5. High priority: Specify what to do if the sample is incomplete

[november_lib.py](november_lib.py), lines 47–96, 278–320, 392–440 and 514–621

**Problem.** A random sample can contain only one signal. With only signal 2 in the sample, the linear learner and the neural network selected signal 1 everywhere. Logistic regression stopped with an error.

If the teacher is silent everywhere, the program supplies examples of silence. SG 3 does not permit these examples.

**Changes**

1. Count the states in which the teacher sends a signal before sample selection.
2. If there are too few states, record the available number and the requested number.
3. Do not add examples of silence.
4. If the sample contains only one signal, use a specified rule for that learner.
5. Do not repeat sample selection until both signals occur. This changes the probabilities of sample selection.
6. Use the classifier's signal labels to identify the probability columns.
7. Record the loss of a signal separately from a program error.

**Test.** Test a sample with only signal 1. Repeat with only signal 2. Then test a teacher with no signals and a teacher with one fewer available state than necessary.

The program must identify each condition. It must not supply an example that the teacher did not give.

## 6. High priority: Count silent states for Figure 9

[november_lib.py](november_lib.py), lines 725–741. [vagueness_comp.py](vagueness_comp.py), lines 36–50.

**Problem.** The code measures the distance between two states that have signals. This distance includes one more unit than the number of silent states between them.

| Strategy | Distance | Silent states between different signals |
|---|---:|---:|
| `[1, 2]` | 1 | 0 |
| `[1, 0, 0, 2]` | 3 | 2 |
| `[0, 1, 2]` | 1 | 0 |

**Changes**

1. For two ordered signal groups, calculate `first_2 - last_1 - 1`.
2. For other strategies, examine each continuous group of silent states.
3. Count a group as an interior gap only if different signals occur immediately on its two sides.
4. Record silence at the ends separately.
5. Keep the total number of silent states for comparison with Figure 6.

**Test.** Check the three examples in the table. For `[1, 0, 1]`, the total is 1, but the count between different signals is 0.

## 7. Medium priority: Include valid thresholds and correct the strict probabilities

[november_lib.py](november_lib.py), lines 106–167, 494–502 and 762–765. [utility_comp.py](utility_comp.py), lines 35–39. [vagueness_comp.py](vagueness_comp.py), lines 23–28.

**Problem.** The programs omit the five-neighbor learner (KNN) at thresholds of 0.6 or less. With five votes and two signals, at least three votes select the same signal. At 0.6, this is sufficient.

The strict learner gives probabilities of 0 and 0 in the gap. The paper specifies 0.5 and 0.5. This difference does not change the strict learner's silence above 0.5.

**Changes**

1. Include KNN at 0.55 and 0.6.
2. Identify 0.5 as a separate test outside the main SG 3 rule.
3. Specify how to select neighbors at equal distances.
4. Give each signal a probability of 0.5 in the strict learner's gap.

**Test.** Give signal 1 three votes and signal 2 two votes. At 0.6, KNN must select signal 1. At 0.61, KNN must select silence.

## 8. Medium priority: Correct the graphs and supply the missing figure

[november_lib.py](november_lib.py), lines 249–255, 368–373 and 541–547. [automate_nov_exp.py](automate_nov_exp.py), lines 87–92. [comparison.py](comparison.py), lines 20–38.

**Problem.** The curves start at state 1, but the sample marks start at state 0. The program omits the graph for the last learner.

Figure 9 is empty on page 22 of the [PDF](../../M_and_L.pdf). The program for Figure 10 has only one point for the strict learner. One point does not make the horizontal reference line.

**Changes**

1. Add 1 to each sample position on graphs that start at state 1.
2. Include the last trained learner in the output.
3. Use the recorded sample positions for the gray marks in Figure 7.
4. Make Figure 9 from checked measurements of silent states.
5. Draw the mean utility of the strict learner as a horizontal line in Figure 10.
6. Save the input data and the program for each graph.

**Test.** Run one generation with samples at the first and last states. Check both marks and the last graph. Check Figures 9 and 10 in the new PDF.

## 9. Medium priority: Make the experiment settings repeatable

[automate_nov_exp.py](automate_nov_exp.py), lines 9–59. [november_lib.py](november_lib.py), lines 19–25, 47–96 and 566–581.

**Problem.** The command-line program always uses the neural network. The option `uniform` selects samples by signal group. The option `random` gives each available state the same probability of selection.

The initial strategy can contain an extra signal. For five states and two signals, the code gives `[1, 1, 2, 2, 3]`.

**Changes**

1. Add a control to select the learner.
2. Use `random` for the sampling rule in the paper.
3. Divide the states into the specified number of adjacent groups.
4. Record the sample selection seed and the software versions.
5. Keep warnings about incomplete training.
6. Start experiments only after an explicit command, not when another program imports a file.
7. Save each experiment in a separate directory.

**Test.** For five states and two signals, check that only signals 1 and 2 occur. Repeat the experiment with the same seed. The samples and the results must agree.

## Separate correction to the paper

[M_and_L.tex](../../M_and_L.tex), lines 671–674

**Problem.** The equation for the threshold at the maximum gap gives a value greater than 1. A probability cannot exceed 1.

**Change.** Replace the threshold formula with `T = (n - o + 1) / (n - o + 2)`. Here, n is the number of states and o is the sample size.

**Test.** For n = 100 and o = 20, use T = 81/82. The preceding equation must give a gap of 80. This correction does not require a change to the simulation.
