"""Shared experiment protocol for the Taxi RL project.

Examples (from repository root):
    python experiments.py --stage smoke --env original
    python experiments.py --env original --dry-run
    python experiments.py --env original
    python experiments.py --stage select
    python experiments.py --stage final --env original

Parallel runs and several machines:
    python experiments.py --env modified_k --jobs 6 --shard 0/2   # machine 1
    python experiments.py --env modified_k --jobs 6 --shard 1/2   # machine 2
    python experiments.py --env modified_k --summarise-only       # after copying results
    python experiments.py --env modified_k --jobs 6 --move-incomplete   # resume after a stop

Use --env-factory module:function --env-name NAME for new environments.
"""

import argparse
import contextlib
import csv
import importlib
import json
import shutil
import statistics
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs" / "baseline_pipeline"
DEFAULT_SELECTION = ROOT / "experiment_selection.json"

# Single source of truth for both original and modified environments.
# Shared hyperparameter configurations
CONFIGURATIONS = {

    "DQN": {
        # Default configuration
        "default": {},

        # Exploration fraction
        "exploration_03": {"exploration_fraction": 0.3},
        "exploration_05": {"exploration_fraction": 0.5},
    },

    "PPO": {
        # Default configuration
        "default": {},

        # Learning rate
        "lr_0001": {"learning_rate": 0.0001},
        "lr_001": {"learning_rate": 0.001},

        # Entropy coefficient
        "entropy_001": {"ent_coef": 0.01},
        "entropy_005": {"ent_coef": 0.05},
        "entropy_010": {"ent_coef": 0.10},
        "entropy_030": {"ent_coef": 0.30},

        # Discount factor
        "gamma_095": {"gamma": 0.95},
        "gamma_0999": {"gamma": 0.999},

        # Rollout length
        "rollout_256": {"n_steps": 256},
        "rollout_512": {"n_steps": 512},

        # Combined hyperparameters
        "entropy_gamma": {
            "ent_coef": 0.10,
            "gamma": 0.999
        },
        "entropy_rollout": {
            "ent_coef": 0.10,
            "n_steps": 512
        },
    },

    "A2C": {
        # Default configuration
        "default": {},

        # Learning rate
        "lr_0003": {"learning_rate": 0.0003},
        "lr_001": {"learning_rate": 0.001},

        # Entropy coefficient
        "entropy_001": {"ent_coef": 0.01},
        "entropy_005": {"ent_coef": 0.05},
        "entropy_010": {"ent_coef": 0.10},
        "entropy_030": {"ent_coef": 0.30},

        # Discount factor
        "gamma_095": {"gamma": 0.95},
        "gamma_0999": {"gamma": 0.999},

        # Rollout length
        "rollout_20": {"n_steps": 20},
        "rollout_100": {"n_steps": 100},

        # Combined hyperparameters
        "entropy_gamma": {
            "ent_coef": 0.10,
            "gamma": 0.999
        },
        "entropy_rollout": {
            "ent_coef": 0.10,
            "n_steps": 100
        },
    },
}

# Final targeted A2C experiments
CONFIGURATIONS["A2C"].update({

    "entropy_030_rollout100": {
        "ent_coef": 0.30,
        "n_steps": 100
    },

    "entropy_030_rollout100_norm": {
        "ent_coef": 0.30,
        "n_steps": 100,
        "normalize_advantage": True
    },

    "entropy_050_rollout100_norm": {
        "ent_coef": 0.50,
        "n_steps": 100,
        "normalize_advantage": True
    },
})

# The pilot seed is deliberately excluded from the final training seeds.
PROTOCOL = {
    "smoke": {
        "total_timesteps": 2_000,
        "seeds": [42],
        "eval_freq": 1_000,
        "n_periodic_episodes": 5,
        "save_freq": 1_000,
        "n_final_episodes": 10,
        "periodic_first_seed": 12_000,
        "final_first_seed": 20_000,
    },
    "pilot": {
        "total_timesteps": 1_000_000,
        "seeds": [42],
        "eval_freq": 50_000,
        "n_periodic_episodes": 100,
        "save_freq": 250_000,
        "n_final_episodes": 1_000,
        "periodic_first_seed": 12_000,
        "final_first_seed": 20_000,
    },
    "final": {
        "total_timesteps": 1_000_000,
        "seeds": [43, 44, 45, 46, 47],
        "eval_freq": 50_000,
        "n_periodic_episodes": 100,
        "save_freq": 250_000,
        "n_final_episodes": 1_000,
        "periodic_first_seed": 12_000,
        "final_first_seed": 30_000,
    },
}


# Same names as baseline_pipeline.ENV_FACTORIES (kept here so that --dry-run
# and --stage select work without importing the RL libraries).
# modified_k / modified_d = one-hot + fuel + reward settings K / D (envs.factory).
ENVIRONMENTS = ["original", "features", "fuel", "modified_k", "modified_d"]


def import_callable(spec):
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError("Use module:function syntax")
    function = getattr(importlib.import_module(module), name)
    if not callable(function):
        raise TypeError(f"Not callable: {spec}")
    return function


def read_summary(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 1:
        raise ValueError(f"Expected one summary row: {path}")
    return rows[0]


def run_directory(stage, env_name, algorithm, config_name, seed):
    steps = PROTOCOL[stage]["total_timesteps"]
    return RUNS / stage / f"{env_name}_{algorithm}_{config_name}_seed{seed}_{steps}"


def read_selection(path):
    with path.open(encoding="utf-8") as file:
        selection = json.load(file)
    chosen = selection["selected"]
    if set(chosen) != set(CONFIGURATIONS):
        raise ValueError("Selection must contain DQN, PPO and A2C")
    for algorithm, name in chosen.items():
        if name not in CONFIGURATIONS[algorithm]:
            raise ValueError(f"Unknown configuration: {algorithm}/{name}")
    return chosen


def build_plan(stage, algorithms, selected=None):
    plan = []
    # Run defaults for all algorithms before their alternatives.
    names_by_algorithm = {}
    for algorithm in algorithms:
        configs = CONFIGURATIONS[algorithm]
        if stage == "smoke":
            names = ["default"]
        elif stage == "pilot":
            names = list(configs)
        else:
            # Keep the default control and the selected configuration.
            # Do not train the same configuration twice if default wins.
            names = list(dict.fromkeys(["default", selected[algorithm]]))
        names_by_algorithm[algorithm] = names
    for index in range(max(map(len, names_by_algorithm.values()))):
        for algorithm, names in names_by_algorithm.items():
            if index >= len(names):
                continue
            name = names[index]
            for seed in PROTOCOL[stage]["seeds"]:
                plan.append((algorithm, name, seed, dict(CONFIGURATIONS[algorithm][name])))
    return plan


def expected_config(stage, env_name, algorithm, name, seed, hyperparameters):
    settings = PROTOCOL[stage]
    return {
        "algorithm": algorithm,
        "environment": env_name,
        "seed": seed,
        "config_name": name,
        "hyperparameters": hyperparameters,
        "total_timesteps": settings["total_timesteps"],
        "eval_freq": settings["eval_freq"],
        "n_periodic_episodes": settings["n_periodic_episodes"],
        "periodic_first_seed": settings["periodic_first_seed"],
        "save_freq": settings["save_freq"],
        "n_final_episodes": settings["n_final_episodes"],
        "final_first_seed": settings["final_first_seed"],
    }


# summary.csv is written last by train_agent, so it marks a finished run.
# train.monitor.csv and final_model.zip are not required: the submitted
# results leave out the (large) training monitors and the pilot models.
REQUIRED_FILES = ["config.json", "summary.csv", "evaluation.csv", "learning_curve.csv"]


def is_incomplete(run_dir):
    """A run directory exists but training/evaluation did not finish."""
    return run_dir.exists() and not all((run_dir / name).is_file() for name in REQUIRED_FILES)


def check_completed(run_dir, expected):
    """Never silently reuse incomplete runs or results from other settings."""
    if not run_dir.exists():
        return False
    if is_incomplete(run_dir):
        raise RuntimeError(f"Incomplete run: {run_dir}\n"
                           "Move this directory aside before retrying.")
    with (run_dir / "config.json").open(encoding="utf-8") as file:
        actual = json.load(file)
    differences = [key for key, value in expected.items() if actual.get(key) != value]
    if differences:
        raise RuntimeError(f"Existing run has different settings ({differences}): {run_dir}")
    summary = read_summary(run_dir / "summary.csv")
    if int(summary["timesteps"]) < expected["total_timesteps"]:
        raise RuntimeError(f"Run did not reach requested training budget: {run_dir}")
    return True


def select_from_original(path):
    """Select once using original pilot validation results, not final test data."""
    selected = {}
    scores = {}
    for algorithm, configs in CONFIGURATIONS.items():
        candidates = []
        for name, hyperparameters in configs.items():
            run_dir = run_directory("pilot", "original", algorithm, name, 42)
            expected = expected_config("pilot", "original", algorithm, name, 42, hyperparameters)
            if not check_completed(run_dir, expected):
                raise FileNotFoundError(f"Missing original pilot run: {run_dir}")
            row = read_summary(run_dir / "summary.csv")
            candidates.append({
                "config": name,
                "success_rate": float(row["success_rate"]),
                "mean_reward": float(row["mean_reward"]),
                "mean_steps": float(row["mean_steps"]),
            })
        # Primary task metric: delivery success. Break ties with reward,
        # then episode length; preserve default on exact ties.
        best = max(candidates, key=lambda x: (x["success_rate"], x["mean_reward"], -x["mean_steps"]))
        selected[algorithm] = best["config"]
        scores[algorithm] = candidates
    document = {
        "selection_environment": "original",
        "selection_stage": "pilot",
        "selection_seed": 42,
        "criterion": "highest success rate, then highest reward, then lowest mean steps; default on exact tie",
        "selected": selected,
        "pilot_scores": scores,
    }
    # Avoid replacing a selection once shared with the group.
    if path.exists():
        with path.open(encoding="utf-8") as file:
            old = json.load(file)
        if old != document:
            raise FileExistsError(f"Selection already exists with different contents: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(document, file, indent=2)
            file.write("\n")
    print(json.dumps(selected, indent=2))
    print(f"Share this file with the group: {path}")


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_summaries(stage, env_name):
    """Export all completed runs for this environment, including other algos."""
    rows = []
    stage_dir = RUNS / stage
    for path in sorted(stage_dir.glob(f"{env_name}_*/summary.csv")):
        row = read_summary(path)
        if row.get("environment") == env_name:
            # Runs made before mean_original_reward existed had no reward
            # wrapper, so their original reward is the environment reward.
            if not row.get("mean_original_reward"):
                row["mean_original_reward"] = row["mean_reward"]
            rows.append(row)
    if not rows:
        return
    # Old and new runs may have their columns in a different order.
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    rows = [{key: row.get(key, "") for key in fieldnames} for row in rows]
    write_csv(stage_dir / f"summary_{env_name}.csv", rows)
    # Aggregate across independently trained models, not across episodes.
    groups = {}
    for row in rows:
        key = (row["algorithm"], row["config"])
        groups.setdefault(key, []).append(row)
    aggregates = []
    metrics = ["mean_reward", "mean_original_reward", "success_rate", "mean_steps",
               "fuel_exhaustion_rate", "training_time"]
    for (algorithm, config), group in sorted(groups.items()):
        aggregate = {"environment": env_name, "algorithm": algorithm,
                     "config": config, "n_training_seeds": len(group)}
        for metric in metrics:
            values = [float(row[metric]) for row in group]
            aggregate[f"{metric}_mean"] = statistics.mean(values)
            aggregate[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else ""
        aggregates.append(aggregate)
    write_csv(stage_dir / f"aggregate_{env_name}.csv", aggregates)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["smoke", "pilot", "select", "final"], default="pilot")
    parser.add_argument("--env", choices=ENVIRONMENTS, default="original")
    parser.add_argument("--env-factory", help="New environment factory: module:function")
    parser.add_argument("--env-name", help="Unique name for custom environment")
    parser.add_argument("--success-fn", help="Optional custom success rule: module:function")
    parser.add_argument("--algorithms", nargs="+", choices=list(CONFIGURATIONS),
                        default=list(CONFIGURATIONS))
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--dry-run", action="store_true", help="Print plan without training")
    parser.add_argument("--jobs", type=int, default=1,
                        help="runs trained at the same time, one process and one core each")
    parser.add_argument("--shard", type=parse_shard, default=(0, 1), metavar="I/N",
                        help="train only part I of N of the plan (split across machines)")
    parser.add_argument("--move-incomplete", action="store_true",
                        help="move interrupted runs to <stage>/_incomplete/ and train them again")
    parser.add_argument("--summarise-only", action="store_true",
                        help="only rebuild the summary/aggregate CSVs (e.g. after copying results)")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    if args.stage == "select":
        if args.dry_run:
            parser.error("--dry-run is for training stages")
        select_from_original(args.selection)
        return
    if bool(args.env_factory) != bool(args.env_name):
        parser.error("--env-factory and --env-name must be provided together")
    if args.env_name and (not args.env_name.replace("_", "").replace("-", "").isalnum()
                          or args.env_name in ENVIRONMENTS):
        parser.error("Use a unique custom environment name with letters, digits, _ or -")
    env_name = args.env_name or args.env
    if args.summarise_only:
        collect_summaries(args.stage, env_name)
        print(f"Summaries rebuilt in {RUNS / args.stage}", flush=True)
        return
    selected = read_selection(args.selection) if args.stage == "final" else None
    plan = build_plan(args.stage, list(dict.fromkeys(args.algorithms)), selected)
    # Keep the numbering of the full plan; each machine takes every n-th run.
    shard_index, shard_total = args.shard
    plan = [(i, run) for i, run in enumerate(plan, 1) if (i - 1) % shard_total == shard_index]
    settings = PROTOCOL[args.stage]
    shard_text = f" | Shard: {shard_index}/{shard_total}" if shard_total > 1 else ""
    print(f"Stage: {args.stage} | Environment: {env_name} | Runs: {len(plan)}{shard_text}", flush=True)
    print(f"Requested training steps per run: {settings['total_timesteps']:,}", flush=True)
    for i, (algorithm, name, seed, hyperparameters) in plan:
        print(f"{i:2d}. {algorithm:3s} | {name:16s} | seed={seed} | {hyperparameters}", flush=True)
    if args.dry_run:
        return

    # Lazy import allows --help, --dry-run and --stage select without RL dependencies.
    from baseline_pipeline import ENV_FACTORIES, train_agent, taxi_success
    factory = import_callable(args.env_factory) if args.env_factory else ENV_FACTORIES[args.env]
    success_fn = import_callable(args.success_fn) if args.success_fn else taxi_success
    if args.env_factory and not args.success_fn:
        print("WARNING: confirm custom environment uses is_success/out_of_fuel "
              "or that terminated exclusively represents delivery.", flush=True)
    stage_dir = RUNS / args.stage
    training_settings = {key: value for key, value in settings.items() if key != "seeds"}
    todo = []
    for i, (algorithm, name, seed, hyperparameters) in plan:
        run_dir = run_directory(args.stage, env_name, algorithm, name, seed)
        expected = expected_config(args.stage, env_name, algorithm, name, seed, hyperparameters)
        # Match the saved factory name as well as numerical settings.
        expected["env_factory"] = getattr(factory, "__qualname__", repr(factory))
        if args.move_incomplete and is_incomplete(run_dir):
            move_aside(run_dir)
        if check_completed(run_dir, expected):
            print(f"[{i}] Already completed: {run_dir.name}", flush=True)
            continue
        kwargs = dict(algorithm=algorithm, seed=seed, hyperparameters=hyperparameters,
                      config_name=name, env_factory=factory, env_name=env_name,
                      success_fn=success_fn, results_dir=stage_dir, **training_settings)
        todo.append((f"[{i}]", run_dir, kwargs))
    collect_summaries(args.stage, env_name)

    failures = []
    if args.jobs == 1:
        for label, run_dir, kwargs in todo:
            print(f"\n{label} Starting: {run_dir.name}", flush=True)
            train_agent(**kwargs)
            collect_summaries(args.stage, env_name)
    elif todo:
        failures = run_parallel(todo, args.jobs, args.stage, env_name)
    print(f"\nFinished. Results: {stage_dir}", flush=True)
    if failures:
        print(f"{len(failures)} run(s) failed: {', '.join(failures)}", flush=True)
        sys.exit(1)


def parse_shard(text):
    index, separator, total = text.partition("/")
    try:
        index, total = int(index), int(total)
    except ValueError:
        raise argparse.ArgumentTypeError("shard must be i/n, e.g. 0/2") from None
    if not separator or not 0 <= index < total:
        raise argparse.ArgumentTypeError("shard must be i/n with 0 <= i < n")
    return index, total


def move_aside(run_dir):
    """Move an interrupted run out of the way (never delete it)."""
    target = run_dir.parent / "_incomplete" / f"{run_dir.name}_{time.strftime('%Y%m%d-%H%M%S')}"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(run_dir), str(target))
    print(f"Moved incomplete run to {target}", flush=True)


def train_in_subprocess(log_path, train_kwargs):
    """Train one run in a worker process, with its output in a log file."""
    import torch
    from baseline_pipeline import train_agent
    torch.set_num_threads(1)  # one core per run, so several runs share the CPU
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            _, _, summary = train_agent(**train_kwargs)
        except BaseException:
            traceback.print_exc()
            raise
    return summary


def run_parallel(todo, jobs, stage, env_name):
    """Run (label, run_dir, train_kwargs) items with up to `jobs` processes."""
    log_dir = RUNS / stage / "_logs"
    failures = []
    start = time.time()
    # A fresh process per run: no state carried between runs.
    with ProcessPoolExecutor(max_workers=jobs, max_tasks_per_child=1) as pool:
        futures = {}
        for label, run_dir, kwargs in todo:
            future = pool.submit(train_in_subprocess, log_dir / f"{run_dir.name}.log", kwargs)
            futures[future] = (label, run_dir)
        print(f"Running {len(todo)} runs, {jobs} at a time. Logs: {log_dir}", flush=True)
        for done, future in enumerate(as_completed(futures), 1):
            label, run_dir = futures[future]
            minutes = (time.time() - start) / 60
            try:
                summary = future.result()
            except Exception as error:  # keep the other runs going
                failures.append(run_dir.name)
                print(f"[{done}/{len(todo)}] FAILED {label} {run_dir.name}: {error!r} "
                      f"(see {log_dir / (run_dir.name + '.log')})", flush=True)
                continue
            print(f"[{done}/{len(todo)}] done {label} {run_dir.name} | "
                  f"success {float(summary['success_rate']):.1f}% | "
                  f"original reward {float(summary['mean_original_reward']):.2f} | "
                  f"{float(summary['training_time']) / 60:.1f} min | elapsed {minutes:.0f} min",
                  flush=True)
            collect_summaries(stage, env_name)
    return failures


if __name__ == "__main__":
    main()
