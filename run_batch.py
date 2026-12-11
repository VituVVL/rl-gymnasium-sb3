"""Launch a batch of train.py runs in parallel, one process per run.

Batches:
    ablation  PPO on the modified env with the 4 reward configurations
              (no penalty/no shaping, penalty only, shaping only, both)
    ladder    PPO adding one modification at a time:
              original -> +features -> +features+fuel -> +features+fuel+reward
    single    PPO with each modification on its own: features / fuel / reward
              (with the ladder, it shows the effect of each change in isolation)
    final     every algorithm (PPO, A2C, DQN) on both envs (original, modified)

Examples:
    python run_batch.py ablation --dry-run              # list the runs, train nothing
    python run_batch.py ablation --seeds 0 1 2 --jobs 6
    python run_batch.py ladder --seeds 0 1 2 --algo dqn # the ladder with another algorithm
    python run_batch.py final --seeds 0 1 2 3 4 --shard 0/4   # this machine's quarter
    python run_batch.py final --extra "--penalty 0"     # extra args for every run

Runs whose model already exists in models/ are skipped, so an interrupted
batch can simply be started again. Each run's output goes to logs/<run>.log.
"""

import argparse
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from train import parse_args as parse_train_args
from train import run_name

ALGOS = ("ppo", "a2c", "dqn")
ENVS = ("original", "modified")
ABLATION_CONFIGS = (
    ["--penalty", "0", "--no-shaping"],
    ["--penalty", "-20", "--no-shaping"],
    ["--penalty", "0"],
    ["--penalty", "-20"],
)
LADDER_MODS = ([], ["features"], ["features", "fuel"], ["features", "fuel", "reward"])
SINGLE_MODS = (["features"], ["fuel"], ["reward"])
BATCHES = ("ablation", "ladder", "single", "final")


def build_runs(batch: str, seeds: list[int], timesteps: int, extra: list[str], algo: str = "ppo") -> list[list[str]]:
    """Return the train.py argument list of every run in the batch."""
    common = ["--timesteps", str(timesteps), *extra]
    runs = []
    if batch == "ablation":
        for config in ABLATION_CONFIGS:
            for seed in seeds:
                runs.append(["--algo", algo, "--env", "modified", "--seed", str(seed),
                             "--tag", "ablation", *config, *common])
    elif batch in ("ladder", "single"):
        for mods in LADDER_MODS if batch == "ladder" else SINGLE_MODS:
            for seed in seeds:
                runs.append(["--algo", algo, "--mods", *mods, "--seed", str(seed),
                             "--tag", "mods", *common])
    elif batch == "final":
        for algo in ALGOS:
            for env in ENVS:
                for seed in seeds:
                    runs.append(["--algo", algo, "--env", env, "--seed", str(seed),
                                 "--tag", "final", *common])
    return runs


def parse_shard(text: str) -> tuple[int, int]:
    index, total = (int(x) for x in text.split("/"))
    if not 0 <= index < total:
        raise argparse.ArgumentTypeError("shard must be i/n with 0 <= i < n")
    return index, total


def run_one(train_args: list[str], name: str) -> tuple[str, int, float]:
    log_path = Path("logs") / f"{name}.log"
    start = time.time()
    with open(log_path, "w") as log:
        result = subprocess.run([sys.executable, "-W", "ignore", "train.py", *train_args],
                                stdout=log, stderr=subprocess.STDOUT)
    return name, result.returncode, time.time() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("batch", choices=BATCHES)
    parser.add_argument("--algo", choices=ALGOS, default="ppo", help="algorithm for ablation/ladder/single")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="runs in parallel (default: half the logical cores, ~ physical cores)")
    parser.add_argument("--shard", type=parse_shard, default=(0, 1),
                        help="i/n: run only the i-th of n slices (split a batch across machines)")
    parser.add_argument("--extra", default="", help="extra train.py arguments for every run, in quotes")
    parser.add_argument("--dry-run", action="store_true", help="only list the runs")
    args = parser.parse_args()

    all_runs = build_runs(args.batch, args.seeds, args.timesteps, shlex.split(args.extra), args.algo)
    index, total = args.shard
    runs = all_runs[index::total]

    todo = []
    for train_args in runs:
        name = run_name(parse_train_args(train_args))
        done = (Path("models") / f"{name}.zip").exists()
        print(f"  {'skip' if done else 'todo'}  {name}")
        if not done:
            todo.append((train_args, name))

    print(f"\n{len(todo)} to train ({len(runs) - len(todo)} already done), {args.jobs} in parallel"
          + (f", shard {index}/{total}" if total > 1 else ""))
    if args.dry_run or not todo:
        return

    Path("logs").mkdir(exist_ok=True)
    start = time.time()
    failed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_one, train_args, name) for train_args, name in todo]
        for i, future in enumerate(as_completed(futures), 1):
            name, code, seconds = future.result()
            status = "ok" if code == 0 else f"FAILED (code {code}, see logs/{name}.log)"
            print(f"[{i}/{len(todo)}] {name}: {status} in {seconds / 60:.1f} min")
            if code != 0:
                failed.append(name)

    print(f"\nBatch finished in {(time.time() - start) / 60:.1f} min, {len(failed)} failed")
    for name in failed:
        print(f"  failed: {name}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
