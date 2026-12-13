"""Reusable Taxi training and evaluation pipeline for DQN, PPO and A2C.

Run from the repository root, or import train_agent/evaluate_agent.
Custom environments must be supplied as factories that return a fresh Gymnasium
instance on every call. No training runs automatically when importing this file.
"""

import argparse
import functools
import importlib
import inspect
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import stable_baselines3 as sb3
import torch
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor


ALGORITHMS = {"DQN": DQN, "PPO": PPO, "A2C": A2C}
AGENT_COLOURS = {
    "Random": "tab:blue", "DQN": "tab:green",
    "PPO": "tab:orange", "A2C": "tab:purple",
}
PROJECT_ROOT = Path(__file__).resolve().parent
# The repository's existing .gitignore excludes runs/.
RESULTS_DIR = PROJECT_ROOT / "runs" / "baseline_pipeline"


def make_original_env():
    return gym.make("Taxi-v4")


def make_features_env():
    from envs.wrappers import TaxiFeatureObservation
    return TaxiFeatureObservation(make_original_env())


def make_fuel_env():
    from envs.wrappers import TaxiFuel
    return TaxiFuel(make_features_env())


def make_modified_k_env(gamma=0.99):
    """One-hot + fuel + reward setting K, built by envs.factory (shared with train.py)."""
    from envs.factory import make_modified_k_env as factory
    return factory(gamma=gamma)


def make_modified_d_env(gamma=0.99):
    """One-hot + fuel + reward setting D, built by envs.factory (shared with train.py)."""
    from envs.factory import make_modified_d_env as factory
    return factory(gamma=gamma)


ENV_FACTORIES = {"original": make_original_env, "features": make_features_env,
                 "fuel": make_fuel_env, "modified_k": make_modified_k_env,
                 "modified_d": make_modified_d_env}


SB3_DEFAULT_GAMMA = 0.99  # same default for DQN, PPO and A2C


def bind_agent_gamma(env_factory, hyperparameters):
    """Give the agent's discount factor to factories that take a ``gamma``.

    Potential-based shaping only keeps the optimal policy unchanged when it
    uses the agent's gamma, so the environment cannot keep a fixed 0.99 when a
    configuration changes gamma. Factories without ``gamma`` are unchanged.
    Returns the factory to use and the gamma given to it (or None).
    """
    try:
        parameters = inspect.signature(env_factory).parameters
    except (TypeError, ValueError):
        return env_factory, None
    if "gamma" not in parameters:
        return env_factory, None
    gamma = float(hyperparameters.get("gamma", SB3_DEFAULT_GAMMA))
    return functools.partial(env_factory, gamma=gamma), gamma


def taxi_success(terminated, truncated, info):
    """Success rule for original Taxi and the fuel wrapper in the supplied repo.

    For other modified environments, verify this rule or pass a custom success_fn.
    """
    if info.get("out_of_fuel", False):
        return False
    return bool(info.get("is_success", terminated))


def evaluate_agent(model, n_episodes=1000, first_seed=1000,
                   env_factory=make_original_env, success_fn=taxi_success):
    """Evaluate frozen model weights with deterministic action selection."""
    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive")
    eval_env = env_factory()
    results = []
    try:
        for episode in range(n_episodes):
            seed = first_seed + episode
            observation, info = eval_env.reset(seed=seed)
            total_reward = 0.0
            # Reward of the unmodified Taxi; reward wrappers keep it in
            # info["original_reward"], so environments stay comparable.
            original_reward = 0.0
            steps = 0
            done = False
            while not done:
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = eval_env.step(
                    int(np.asarray(action).item())
                )
                total_reward += reward
                original_reward += info.get("original_reward", reward)
                steps += 1
                done = terminated or truncated
            results.append({
                "episode": episode + 1,
                "seed": seed,
                "reward": total_reward,
                "original_reward": original_reward,
                "steps": steps,
                "success": int(success_fn(terminated, truncated, info)),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "out_of_fuel": bool(info.get("out_of_fuel", False)),
            })
    finally:
        eval_env.close()
    return pd.DataFrame(results)


def summarise_evaluation(results):
    return {
        "mean_reward": float(results["reward"].mean()),
        "mean_original_reward": float(results["original_reward"].mean()),
        "success_rate": float(results["success"].mean() * 100),
        "mean_steps": float(results["steps"].mean()),
        "fuel_exhaustion_rate": float(results["out_of_fuel"].mean() * 100),
    }


class EvaluationCallback(BaseCallback):
    """Record periodic evaluations and save intermediate model weights."""

    def __init__(self, run_dir, env_factory, eval_freq=50_000,
                 n_eval_episodes=100, save_freq=250_000,
                 first_seed=12_000, success_fn=taxi_success):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.env_factory = env_factory
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.save_freq = save_freq
        self.first_seed = first_seed
        self.success_fn = success_fn
        self.history = []
        self.eval_seconds = 0.0

    def record_evaluation(self):
        start = time.perf_counter()
        results = evaluate_agent(
            self.model, self.n_eval_episodes, self.first_seed,
            self.env_factory, self.success_fn,
        )
        metrics = {"timesteps": self.num_timesteps,
                   **summarise_evaluation(results)}
        # At training end, replace an evaluation at the same timestep with
        # one that reflects the final weight update (important for PPO/A2C).
        if self.history and self.history[-1]["timesteps"] == self.num_timesteps:
            self.history[-1] = metrics
        else:
            self.history.append(metrics)
        pd.DataFrame(self.history).to_csv(
            self.run_dir / "learning_curve.csv", index=False)
        print(f"Steps: {self.num_timesteps:,} | "
              f"Reward: {metrics['mean_reward']:.2f} | "
              f"Original reward: {metrics['mean_original_reward']:.2f} | "
              f"Success: {metrics['success_rate']:.2f}% | "
              f"Mean length: {metrics['mean_steps']:.2f}", flush=True)
        self.eval_seconds += time.perf_counter() - start

    def _on_training_start(self):
        self.record_evaluation()

    def _on_step(self):
        # The pipeline uses a single training environment.
        if self.num_timesteps % self.eval_freq == 0:
            self.record_evaluation()
        if self.num_timesteps % self.save_freq == 0:
            self.model.save(self.run_dir / f"checkpoint_{self.num_timesteps}")
        return True

    def _on_training_end(self):
        self.record_evaluation()


def train_agent(algorithm, total_timesteps=1_000_000, seed=42,
                hyperparameters=None, config_name="default",
                env_factory=make_original_env, env_name="original",
                eval_freq=50_000, n_periodic_episodes=100,
                save_freq=250_000, n_final_episodes=1000,
                final_first_seed=1000, periodic_first_seed=12_000,
                success_fn=taxi_success, results_dir=RESULTS_DIR):
    """Train one fresh agent and save its configuration, metrics and models."""
    algorithm = algorithm.upper()
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    if min(total_timesteps, eval_freq, save_freq,
           n_periodic_episodes, n_final_episodes) <= 0:
        raise ValueError("Training budgets and evaluation intervals must be positive")
    if not (final_first_seed + n_final_episodes <= periodic_first_seed or
            periodic_first_seed + n_periodic_episodes <= final_first_seed):
        raise ValueError("Periodic and final evaluation seed ranges must not overlap")
    hyperparameters = dict(hyperparameters or {})
    run_name = f"{env_name}_{algorithm}_{config_name}_seed{seed}_{total_timesteps}"
    run_dir = Path(results_dir) / run_name
    # Prevent silent replacement of an existing experiment.
    run_dir.mkdir(parents=True, exist_ok=False)

    config = {
        "algorithm": algorithm, "environment": env_name,
        "env_factory": getattr(env_factory, "__qualname__", repr(env_factory)),
        "seed": seed, "total_timesteps": total_timesteps,
        "hyperparameters": hyperparameters, "config_name": config_name,
        "policy": "MlpPolicy", "device": "cpu",
        "eval_freq": eval_freq, "n_periodic_episodes": n_periodic_episodes,
        "periodic_first_seed": periodic_first_seed, "save_freq": save_freq,
        "n_final_episodes": n_final_episodes, "final_first_seed": final_first_seed,
        "gymnasium_version": gym.__version__, "sb3_version": sb3.__version__,
        "torch_version": str(torch.__version__),
    }
    # Done after recording env_factory, whose name identifies completed runs.
    env_factory, env_gamma = bind_agent_gamma(env_factory, hyperparameters)
    if env_gamma is not None:
        config["env_gamma"] = env_gamma
    with (run_dir / "config.json").open("w") as file:
        json.dump(config, file, indent=4)

    train_env = Monitor(env_factory(), filename=str(run_dir / "train.monitor.csv"))
    try:
        model = ALGORITHMS[algorithm](
            "MlpPolicy", train_env, seed=seed, device="cpu",
            verbose=0, **hyperparameters,
        )
        if env_gamma is not None and model.gamma != env_gamma:
            raise ValueError(f"Environment gamma {env_gamma} differs from agent gamma {model.gamma}")
        callback = EvaluationCallback(
            run_dir, env_factory, eval_freq, n_periodic_episodes,
            save_freq, periodic_first_seed, success_fn,
        )
        print(f"\nTraining {algorithm} | {env_name} | {config_name} | seed {seed}",
              flush=True)
        start_time = time.perf_counter()
        model.learn(total_timesteps=total_timesteps, callback=callback)
        training_time = time.perf_counter() - start_time
        model.save(run_dir / "final_model")

        results = evaluate_agent(model, n_final_episodes, final_first_seed,
                                 env_factory, success_fn)
        results.to_csv(run_dir / "evaluation.csv", index=False)
        summary = {
            "algorithm": algorithm, "environment": env_name,
            "config": config_name, "seed": seed,
            "timesteps": model.num_timesteps,
            "training_time": training_time,
            "periodic_evaluation_time": callback.eval_seconds,
            **summarise_evaluation(results),
        }
        pd.DataFrame([summary]).to_csv(run_dir / "summary.csv", index=False)
        print("\nFinal results:\n", pd.Series(summary), flush=True)
        print(f"\nSaved to: {run_dir}", flush=True)
    finally:
        train_env.close()
    return model, results, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    parser.add_argument("--env", choices=list(ENV_FACTORIES), default="original")
    parser.add_argument("--env-factory", help="Custom factory as module:function")
    parser.add_argument("--env-name", help="Label for a custom environment")
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config-name", default="default")
    parser.add_argument("--hyperparameters", default="{}", help="JSON object of overrides")
    parser.add_argument("--eval-freq", type=int, default=50_000)
    parser.add_argument("--periodic-episodes", type=int, default=100)
    parser.add_argument("--save-freq", type=int, default=250_000)
    parser.add_argument("--final-episodes", type=int, default=1000)
    parser.add_argument("--final-first-seed", type=int, default=1000)
    parser.add_argument("--periodic-first-seed", type=int, default=12_000)
    args = parser.parse_args()

    factory = ENV_FACTORIES[args.env]
    env_name = args.env
    if args.env_factory:
        if not args.env_name:
            parser.error("--env-factory requires --env-name")
        module, separator, function = args.env_factory.partition(":")
        if not separator:
            parser.error("--env-factory must use module:function syntax")
        factory = getattr(importlib.import_module(module), function)
        env_name = args.env_name
    elif args.env_name:
        env_name = args.env_name
    hyperparameters = json.loads(args.hyperparameters)
    if not isinstance(hyperparameters, dict):
        parser.error("--hyperparameters must be a JSON object")
    train_agent(
        algorithm=args.algorithm, total_timesteps=args.timesteps, seed=args.seed,
        config_name=args.config_name, hyperparameters=hyperparameters,
        env_factory=factory, env_name=env_name, eval_freq=args.eval_freq,
        n_periodic_episodes=args.periodic_episodes, save_freq=args.save_freq,
        n_final_episodes=args.final_episodes, final_first_seed=args.final_first_seed,
        periodic_first_seed=args.periodic_first_seed,
    )


if __name__ == "__main__":
    main()
