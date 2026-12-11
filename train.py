"""Train one SB3 agent on the original or the modified Taxi environment.

Each call trains a single (algorithm, environment, seed) combination, so runs
can be split across machines or launched in parallel.

Examples:
    python train.py --algo ppo --env modified --seed 0
    python train.py --algo dqn --env original --seed 1 --timesteps 300000
    python train.py --algo ppo --env modified --seed 0 --penalty 0 --no-shaping --tag ablation
    python train.py --algo ppo --env modified --seed 0 --hp '{"learning_rate": 0.001, "ent_coef": 0.01}'

Outputs (both gitignored):
    models/<run>.zip and models/<run>.json   trained model and its configuration
    runs/<run>/                              TensorBoard logs and progress.csv
"""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

from envs import ENV_VARIANTS, make_taxi_env

ALGORITHMS = {"ppo": PPO, "a2c": A2C, "dqn": DQN}
DEFAULT_GAMMA = 0.99


class TaxiMetricsCallback(BaseCallback):
    """Log task metrics (delivery rate, original return, ...) over the last episodes."""

    def __init__(self, window: int = 100):
        super().__init__()
        self.episodes = deque(maxlen=window)

    def _on_step(self) -> bool:
        new_episode = False
        for info in self.locals["infos"]:
            if "episode_stats" in info:
                self.episodes.append(info["episode_stats"])
                new_episode = True
        if new_episode:
            eps = self.episodes
            self.logger.record("taxi/delivery_rate", np.mean([e["delivered"] for e in eps]))
            self.logger.record("taxi/out_of_fuel_rate", np.mean([e["out_of_fuel"] for e in eps]))
            self.logger.record("taxi/original_return", np.mean([e["original_return"] for e in eps]))
            self.logger.record("taxi/episode_length", np.mean([e["length"] for e in eps]))
            self.logger.record("taxi/illegal_actions", np.mean([e["illegal_actions"] for e in eps]))
        return True


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", choices=ALGORITHMS, required=True)
    parser.add_argument("--env", choices=ENV_VARIANTS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--n-envs", type=int, default=1, help="parallel environments inside one run")
    parser.add_argument("--hp", type=json.loads, default={}, help="JSON dict of algorithm hyperparameters")
    parser.add_argument("--tag", default="", help="extra label in the run name (e.g. ablation, tuning)")
    # Modified environment options
    parser.add_argument("--capacity", type=int, default=8)
    parser.add_argument("--station", type=int, nargs=2, default=[2, 2], metavar=("ROW", "COL"))
    parser.add_argument("--penalty", type=float, default=-20.0, help="out-of-fuel penalty (0 disables)")
    parser.add_argument("--no-shaping", action="store_true", help="disable potential-based shaping")
    return parser.parse_args(argv)


def run_name(args) -> str:
    parts = [args.algo, args.env]
    if args.env == "modified":
        parts.append(f"pen{abs(args.penalty):g}" + ("" if args.no_shaping else "-shp"))
    if args.tag:
        parts.append(args.tag)
    parts.append(f"s{args.seed}")
    return "_".join(parts)


def main():
    args = parse_args()
    torch.set_num_threads(1)  # one core per run, so several runs can go in parallel

    gamma = args.hp.get("gamma", DEFAULT_GAMMA)  # shaping must use the agent's gamma
    env_kwargs = dict(variant=args.env)
    if args.env == "modified":
        env_kwargs.update(
            capacity=args.capacity,
            station=tuple(args.station),
            out_of_fuel_penalty=args.penalty,
            shaping=not args.no_shaping,
            gamma=gamma,
        )

    name = run_name(args)
    log_dir = Path("runs") / name
    model_path = Path("models") / name
    model_path.parent.mkdir(exist_ok=True)

    env = make_vec_env(make_taxi_env, n_envs=args.n_envs, seed=args.seed, env_kwargs=env_kwargs)
    model = ALGORITHMS[args.algo]("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0, **args.hp)
    model.set_logger(configure(str(log_dir), ["stdout", "csv", "tensorboard"]))

    print(f"Training {name} for {args.timesteps:,} steps")
    start = time.time()
    model.learn(total_timesteps=args.timesteps, callback=TaxiMetricsCallback())
    elapsed = time.time() - start

    model.save(model_path)
    config = {
        "run": name,
        "algo": args.algo,
        "seed": args.seed,
        "timesteps": args.timesteps,
        "n_envs": args.n_envs,
        "hyperparameters": args.hp,
        "env": env_kwargs,
        "train_seconds": round(elapsed, 1),
    }
    model_path.with_suffix(".json").write_text(json.dumps(config, indent=2))
    print(f"Done in {elapsed / 60:.1f} min -> {model_path}.zip")


if __name__ == "__main__":
    main()
