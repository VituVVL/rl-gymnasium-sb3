"""Justify the fuel capacity used by the TaxiFuel wrapper.

For every one of the 300 possible initial tasks (taxi position x passenger
location x destination), a breadth-first search over (state, fuel) finds the
shortest successful episode under the same rules as ``envs.TaxiFuel``:

- each movement action uses one unit of fuel (also when hitting a wall);
- moving onto the station refills the tank;
- trying to move with an empty tank is a failure.

For each station and capacity it reports:
- the share of tasks that are solvable at all;
- the mean number of extra steps compared to the unlimited-fuel optimum.

Usage:
    python analysis/fuel_capacity.py
    python analysis/fuel_capacity.py --stations 2,2 0,2 --min-cap 6 --max-cap 16
"""

import argparse
from collections import deque

import gymnasium as gym
import numpy as np

MOVE_ACTIONS = (0, 1, 2, 3)
N_ACTIONS = 6


def initial_states(env):
    """All states an episode can start in (passenger not at its destination)."""
    for row in range(5):
        for col in range(5):
            for pass_loc in range(4):
                for dest in range(4):
                    if pass_loc != dest:
                        yield env.encode(row, col, pass_loc, dest)


def shortest_episode(env, start, capacity=None, station=None):
    """Return (steps, moves) of the shortest successful episode, or None.

    With ``capacity=None`` fuel is unlimited (original Taxi).
    """
    start_key = (start, capacity)
    dist = {start_key: (0, 0)}
    queue = deque([start_key])
    while queue:
        state, fuel = queue.popleft()
        steps, moves = dist[(state, fuel)]
        for action in range(N_ACTIONS):
            _, next_state, _, done = env.P[state][action][0]
            is_move = action in MOVE_ACTIONS
            next_fuel = fuel
            if capacity is not None and is_move:
                if fuel == 0:
                    continue  # empty tank -> failure
                row, col, _, _ = env.decode(next_state)
                next_fuel = capacity if (row, col) == station else fuel - 1
            if done:
                return steps + 1, moves + is_move
            key = (next_state, next_fuel)
            if key not in dist:
                dist[key] = (steps + 1, moves + is_move)
                queue.append(key)
    return None


def parse_station(text):
    row, col = (int(x) for x in text.split(","))
    return row, col


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stations", nargs="+", type=parse_station, default=[(2, 2), (0, 2)])
    parser.add_argument("--min-cap", type=int, default=6)
    parser.add_argument("--max-cap", type=int, default=16)
    args = parser.parse_args()

    env = gym.make("Taxi-v4").unwrapped
    starts = list(initial_states(env))
    base = np.array([shortest_episode(env, s) for s in starts])
    base_steps, base_moves = base[:, 0], base[:, 1]

    print(f"Tasks: {len(starts)}")
    print(f"Moves of the optimal episode (unlimited fuel): min={base_moves.min()} "
          f"max={base_moves.max()} mean={base_moves.mean():.1f}\n")

    caps = range(args.min_cap, args.max_cap + 1)
    print("Tasks solvable without refuelling:")
    print("  " + "  ".join(f"cap {c}: {np.mean(base_moves <= c) * 100:.0f}%" for c in caps))

    for station in args.stations:
        print(f"\nStation at {station}  (solvable % / mean extra steps)")
        min_full = None
        for cap in caps:
            results = [shortest_episode(env, s, cap, station) for s in starts]
            solvable = np.array([r is not None for r in results])
            steps = np.array([r[0] if r is not None else np.nan for r in results])
            extra = np.nanmean(steps - base_steps) if solvable.any() else float("nan")
            print(f"  cap {cap:2d}: {solvable.mean() * 100:5.1f}% / +{extra:.2f}")
            if min_full is None and solvable.all():
                min_full = cap
        print(f"  -> smallest capacity with every task solvable: {min_full}")


if __name__ == "__main__":
    main()
