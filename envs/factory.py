"""Single place where the original and modified Taxi environments are built."""

import gymnasium as gym

from envs.wrappers import TaxiEpisodeStats, TaxiFeatureObservation, TaxiFuel, TaxiRewardShaping

ENV_ID = "Taxi-v4"
ENV_VARIANTS = ("original", "modified")


def make_taxi_env(
    variant: str = "modified",
    capacity: int = 8,
    station: tuple[int, int] = (2, 2),
    out_of_fuel_penalty: float = -20.0,
    shaping: bool = True,
    gamma: float = 0.99,
    render_mode: str | None = None,
) -> gym.Env:
    """Build the original Taxi or the modified one, both with episode stats.

    original: Taxi-v4 unchanged (Discrete(500) observation).
    modified: feature observation + limited fuel + reward modifications.
    ``gamma`` must be the same as the agent's discount factor (used by shaping).
    """
    env = gym.make(ENV_ID, render_mode=render_mode)
    if variant == "modified":
        env = TaxiFeatureObservation(env)
        env = TaxiFuel(env, capacity=capacity, station=station)
        env = TaxiRewardShaping(env, out_of_fuel_penalty=out_of_fuel_penalty, shaping=shaping, gamma=gamma)
    elif variant != "original":
        raise ValueError(f"variant must be one of {ENV_VARIANTS}, got {variant!r}")
    return TaxiEpisodeStats(env)
