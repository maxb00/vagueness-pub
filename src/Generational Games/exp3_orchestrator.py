# Orchestrating the experiments supporting Figure 10.
import argparse
import os
from itertools import product
from multiprocessing import get_context

# OpenBLAS commits memory for its thread pool when NumPy/SciPy load.
# Set limits before importing either (including via lib_SG3); spawned workers
# inherit them. Limiting threads after import doesn't release that memory.
if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

import lib_SG3 as lib
import numpy as np
from threadpoolctl import threadpool_limits
from tqdm import tqdm

repeats = 100
generations = 100
states = 1000
signals = 2
samples = 200
thresholds = [i/100 for i in range(50, 100, 5)]
players = [
    lib.SigmoidPlayer, lib.LRPlayer, lib.MLPPlayer,
    lib.Player, lib.LinearFunctionPlayer,
    lib.BayesianLRPlayer, lib.GaussianProcessPlayer # new adds during revision
]

initial_policy = np.arange(states, dtype=np.int64) // (states // signals) + 1


def run_trial(run):
    seed, (t, p, repeat) = run
    try:
        final_player = lib.run_game(
            initial_policy, signals, states, generations, samples, t, player=p, seed=seed
        )[-2]
    except MemoryError as error:
        error.add_note(
            f"{p.__name__}, threshold={t}, repeat={repeat + 1}, seed={seed}. "
            "Check system commit usage and try fewer --workers."
        )
        raise
    except ValueError:
        return None

    gaps = lib.analyze_signal_gaps(final_player)
    if not gaps:
        return None

    bounds = lib.get_sample_bounds(final_player)
    one_g_max = bounds[1][1]
    two_g_min = bounds[2][0]
    v_g_min, v_g_max = next(iter(gaps.values()))
    dist = v_g_max - v_g_min
    return (
        f"{p.__name__},{generations},{states},{signals},{samples},{t},"
        f"{one_g_max},{two_g_min},{v_g_min},{v_g_max},{dist},{seed}"
    )


def main():
    parser = argparse.ArgumentParser(description="Run the vagueness comparison.")
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Seed for the first trial; increments by one per trial (default: %(default)s)",
    )
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.process_cpu_count() or 1) // 2),
        help="Number of worker processes (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    trials = (
        (t, p, repeat) for t, p, repeat in product(thresholds, players, range(repeats))
        if not (p == lib.Player and t <= 0.6)
    )
    # Assign seeds before dispatch so scheduling and extinctions cannot shift them.
    runs = list(enumerate(trials, start=args.seed))
    # Spawn independent interpreters and keep BLAS/OpenMP to one thread per worker.
    with get_context("spawn").Pool(
        args.workers, initializer=threadpool_limits, initargs=(1,)
    ) as pool, open("results_vagueness.csv", "w", buffering=1) as results_file:
        print(
            "algorithm,n_generations,n_states,n_signals,n_samples,threshold,"
            "1(g)max,2(g)min,V(g)min,V(g)max,dist,seed",
            file=results_file,
        )
        # imap preserves experiment order; only the parent writes to the CSV.
        results = pool.imap(run_trial, runs)
        for (seed, (t, p, _)), result in tqdm(zip(runs, results), total=len(runs), desc="Runs"):
            if result is None:
                tqdm.write(f"Extinction check - {p}, {t}, seed={seed}")
            else:
                print(result, file=results_file)


if __name__ == "__main__":
    main()
