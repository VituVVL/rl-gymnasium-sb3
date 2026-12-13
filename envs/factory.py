"""Single place where the Taxi environments are built.

The three modifications can be switched on and off independently:

    features  feature observation instead of the encoded integer state
    fuel      limited fuel with a refuelling station (fuel level in the observation)
    reward    out-of-fuel penalty and/or potential-based shaping

Presets: "original" = no modifications, "modified" = fuel + reward. The
feature observation is left out of "modified": in our tests (2026-12-12) it made
learning much harder than the one-hot encoding that SB3 uses for the original.
"""

from collections.abc import Iterable

import gymnasium as gym

from envs.wrappers import (
    TaxiEpisodeStats,
    TaxiFeatureObservation,
    TaxiFuel,
    TaxiOneHotObservation,
    TaxiRewardShaping,
)

ENV_ID = "Taxi-v4"
MODIFICATIONS = ("features", "fuel", "reward")  # also the order in which they are applied
PRESETS = {"original": (), "modified": ("fuel", "reward")}
ENV_VARIANTS = tuple(PRESETS)


def resolve_mods(mods: Iterable[str] | None = None, variant: str | None = None) -> tuple[str, ...]:
    """Turn a preset name or a list of modifications into a canonical, ordered tuple."""
    if isinstance(mods, str):  # make_taxi_env("original") keeps working
        mods, variant = (None, mods) if variant is None else (mods, variant)
    if mods is not None and variant is not None:
        raise ValueError("give either mods or variant, not both")
    if mods is None:
        variant = variant or "modified"
        if variant not in PRESETS:
            raise ValueError(f"variant must be one of {ENV_VARIANTS}, got {variant!r}")
        mods = PRESETS[variant]
    unknown = set(mods) - set(MODIFICATIONS)
    if unknown:
        raise ValueError(f"unknown modifications {sorted(unknown)}; choose from {MODIFICATIONS}")
    return tuple(m for m in MODIFICATIONS if m in mods)


def env_label(mods: Iterable[str]) -> str:
    """Short name used in run names: original, modified, or e.g. features+fuel."""
    mods = resolve_mods(mods)
    for name, preset in PRESETS.items():
        if mods == preset:
            return name
    return "+".join(mods)


def make_taxi_env(
    mods: Iterable[str] | None = None,
    *,
    variant: str | None = None,
    capacity: int = 8,
    station: tuple[int, int] = (2, 2),
    out_of_fuel_penalty: float = -20.0,
    shaping: bool = True,
    gamma: float = 0.99,
    illegal_action_penalty: float | None = None,
    keep_potential_on_failure: bool = False,
    render_mode: str | None = None,
) -> gym.Env:
    """Build a Taxi environment with the chosen modifications, plus episode stats.

    Either ``mods`` (e.g. ``["features", "fuel"]``) or ``variant``
    ("original" / "modified") can be given; with neither, the "modified" preset is used.
    ``gamma`` must be the same as the agent's discount factor (used by shaping).
    """
    mods = resolve_mods(mods, variant)
    env = gym.make(ENV_ID, render_mode=render_mode)

    if "features" in mods:
        env = TaxiFeatureObservation(env)
    if "fuel" in mods:
        if "features" not in mods:
            env = TaxiOneHotObservation(env)  # fuel needs a vector to append to
        env = TaxiFuel(env, capacity=capacity, station=station)
    if "reward" in mods:
        env = TaxiRewardShaping(env, out_of_fuel_penalty=out_of_fuel_penalty, shaping=shaping, gamma=gamma,
                                illegal_action_penalty=illegal_action_penalty,
                                keep_potential_on_failure=keep_potential_on_failure)

    return TaxiEpisodeStats(env)


# The two reward settings of the final comparison (decided 2026-12-13). Both use
# the same task (one-hot + fuel, capacity 8, station (2,2)) and potential-based
# shaping that keeps the last potential when the tank runs dry (no bonus for
# failing). They differ in how failures are priced, and each one suits a
# different algorithm family in our tests:
#   K: running dry costs the discounted -1 per step until the time limit
#      ("stranded") and illegal pickup/dropoff cost -1 -> PPO/A2C learn, DQN does not.
#   D: no out-of-fuel penalty, illegal pickup/dropoff keep the original -10
#      -> DQN learns, PPO/A2C learn to run dry on purpose.
MODIFIED_CONFIGS = {
    "modified_k": dict(out_of_fuel_penalty="stranded", illegal_action_penalty=-1.0,
                       keep_potential_on_failure=True),
    "modified_d": dict(out_of_fuel_penalty=0.0, illegal_action_penalty=None,
                       keep_potential_on_failure=True),
}


def make_modified_k_env(gamma: float = 0.99) -> gym.Env:
    """Modified Taxi with reward setting K (see MODIFIED_CONFIGS).

    Factory with a stable name for the shared experiment pipeline
    (experiments.py --env modified_k). The pipeline passes the agent's
    ``gamma`` so the potential-based shaping matches it.
    """
    return make_taxi_env(mods=("fuel", "reward"), gamma=gamma, **MODIFIED_CONFIGS["modified_k"])


def make_modified_d_env(gamma: float = 0.99) -> gym.Env:
    """Modified Taxi with reward setting D (see MODIFIED_CONFIGS); --env modified_d."""
    return make_taxi_env(mods=("fuel", "reward"), gamma=gamma, **MODIFIED_CONFIGS["modified_d"])
