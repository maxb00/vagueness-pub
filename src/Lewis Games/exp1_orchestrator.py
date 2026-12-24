# orchestrate the experiments reported on in section 3
# in support of in Fig.3 and Fig.4
import os
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product
from tqdm import tqdm
from signaling_game import SignalingGame

EXPERIMENT_NAME = "Experiment L1"

# variables that are held static over the experiment
number_of_world_states = 20
number_of_reci_actions = 20
number_of_signals = 2
number_of_repeats = 1000
reward_param_C = 1
number_of_timesteps_per_game = 100_000
number_of_timesteps_between_checkpoints = 25
per_run_image_choice = "JPG" # "GIF" may incur increased runtime, debugging. None for no image work.
sender_has_null_signal = True
world_state_probability_dist = "uniform" # All states are chosen with equal probability, 
                                         # can also be "normal" to prefer middle states.
null_usage_penalty = 0.0 # a small penalty both players may recieve as in SG2.5. 0.0 in SG2.

# variables that fluctuate between runs
# RANDOM SEED EXPLANATION - In game 1: (when starting_random_seed is 0) 
# * the world state generator is seeded 0
# * the Sender's random signal chooser is seeded with 1
# * the Reciever's random action chooser is seeded with 2
# Then, in the following game, the world state generator will start with 3, and so on.
starting_random_seed = 0 
# Does the reciever use stimulus generalization to reinforce it's actions? Range of values to test.
reciever_stimgen_range = [False, True]
# Reward is C - (D * abs(state - action))
reward_param_D_range = [0.2, 0.25, 0.3]

def run_game(job):
    index, (r_stimgen_choice, reward_param_D, repeat_num) = job
    # Match the serial loop's three RNG seeds regardless of worker scheduling.
    seed = starting_random_seed + 3 * index
    game = SignalingGame(
        number_of_world_states,
        number_of_signals,
        number_of_reci_actions,
        (reward_param_C, reward_param_D),
        sender_has_null_signal,
        r_stimgen_choice,
        world_state_probability_dist,
        null_usage_penalty
    )

    game.set_random_seed(seed)
    try:
        game(
            number_of_timesteps_per_game,
            number_of_timesteps_between_checkpoints,
            repeat_num,
            per_run_image_choice,
            EXPERIMENT_NAME
        )
    except Exception as exc:
        exc.add_note(f"seed={seed}, stimgen={r_stimgen_choice}, D={reward_param_D}, repeat={repeat_num}")
        raise


def main():
    parser = ArgumentParser(description="Run the Experiment L1 parameter sweep.")
    parser.add_argument("--backend", choices=("processes", "threads"), default="processes",
                        help="Processes bypass the GIL; threads share memory and serialize plots.")
    parser.add_argument("--workers", type=int, default=min(4, os.process_cpu_count() or 1),
                        help="Concurrent games (default: up to 4; use 1 for serial execution).")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    jobs = enumerate(product(reciever_stimgen_range, reward_param_D_range, range(number_of_repeats)))
    total = len(reciever_stimgen_range) * len(reward_param_D_range) * number_of_repeats
    if args.workers == 1:
        for job in tqdm(jobs, total=total):
            run_game(job)
        return

    pool = ProcessPoolExecutor if args.backend == "processes" else ThreadPoolExecutor
    with pool(max_workers=args.workers) as executor:
        # Bound pending work so a failure or Ctrl+C won't queue the entire sweep.
        results = executor.map(run_game, jobs, buffersize=2 * args.workers)
        for _ in tqdm(results, total=total):
            pass


if __name__ == "__main__":
    main()
