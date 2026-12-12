"""Custom wrappers for the Taxi-v4 environment."""

import gymnasium as gym
import numpy as np

N_ROWS = 5
N_COLS = 5
N_PASSENGER_LOCS = 5  # R, G, Y, B, or inside the taxi (index 4)
N_DESTINATIONS = 4  # R, G, Y, B
MOVE_ACTIONS = (0, 1, 2, 3)  # south, north, east, west


class TaxiFeatureObservation(gym.ObservationWrapper):
    """Replace the encoded integer state with a feature vector.

    The original observation is a single integer in [0, 500) that encodes
    (taxi_row, taxi_col, passenger_location, destination). This wrapper
    decodes it into 11 floats:

    - taxi_row / 4 and taxi_col / 4 (ordinal, scaled to [0, 1])
    - one-hot passenger location (5 values)
    - one-hot destination (4 values)
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        n_features = 2 + N_PASSENGER_LOCS + N_DESTINATIONS
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(n_features,), dtype=np.float32
        )

    def observation(self, obs: int) -> np.ndarray:
        taxi_row, taxi_col, pass_loc, dest = self.env.unwrapped.decode(obs)

        features = np.zeros(self.observation_space.shape, dtype=np.float32)
        features[0] = taxi_row / (N_ROWS - 1)
        features[1] = taxi_col / (N_COLS - 1)
        features[2 + pass_loc] = 1.0
        features[2 + N_PASSENGER_LOCS + dest] = 1.0
        return features


class TaxiOneHotObservation(gym.ObservationWrapper):
    """Encode the original integer state as a one-hot vector of length 500.

    This is the same representation SB3 builds internally for a Discrete
    observation, so it adds no information. It only exists so that ``TaxiFuel``
    can append the fuel level when the feature observation is not used.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.n_states = int(env.observation_space.n)
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(self.n_states,), dtype=np.float32)

    def observation(self, obs: int) -> np.ndarray:
        one_hot = np.zeros(self.n_states, dtype=np.float32)
        one_hot[obs] = 1.0
        return one_hot


class TaxiFuel(gym.Wrapper):
    """Limited fuel with an automatic refuelling station.

    - Every movement action (south/north/east/west) uses one unit of fuel,
      even when the taxi bumps into a wall. Pickup and dropoff are free.
    - Moving onto the station cell refills the tank to ``capacity``.
    - Trying to move with an empty tank ends the episode (terminated=True,
      ``info["out_of_fuel"] = True``). The reward is not changed here.
    - The remaining fuel, scaled to [0, 1], is appended to the observation,
      so this wrapper must be applied on top of a Box observation
      (``TaxiFeatureObservation`` or ``TaxiOneHotObservation``).
    """

    def __init__(self, env: gym.Env, capacity: int = 8, station: tuple[int, int] = (2, 2)):
        super().__init__(env)
        if not isinstance(env.observation_space, gym.spaces.Box):
            raise TypeError(
                "TaxiFuel needs a Box observation; wrap with TaxiFeatureObservation or TaxiOneHotObservation first."
            )
        if capacity < 1:
            raise ValueError("capacity must be >= 1")

        self.capacity = capacity
        self.station = tuple(station)
        self.fuel = capacity

        inner = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.append(inner.low, 0.0).astype(np.float32),
            high=np.append(inner.high, 1.0).astype(np.float32),
            dtype=np.float32,
        )

    def _taxi_position(self) -> tuple[int, int]:
        taxi_row, taxi_col, _, _ = self.env.unwrapped.decode(self.env.unwrapped.s)
        return int(taxi_row), int(taxi_col)

    def _augment(self, obs: np.ndarray) -> np.ndarray:
        self._last_inner_obs = obs
        return np.append(obs, self.fuel / self.capacity).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.fuel = self.capacity
        info["fuel"] = self.fuel
        info["out_of_fuel"] = False
        return self._augment(obs), info

    def step(self, action):
        is_move = int(action) in MOVE_ACTIONS

        if is_move and self.fuel == 0:
            # Empty tank: the taxi cannot move and the episode ends.
            # The base env is not stepped, so the observation does not change.
            # The -1 matches the original per-step cost of an attempted move.
            info = {"fuel": 0, "out_of_fuel": True}
            return self._augment(self._last_inner_obs), -1.0, True, False, info

        obs, reward, terminated, truncated, info = self.env.step(action)
        if is_move:
            self.fuel -= 1
            if self._taxi_position() == self.station:
                self.fuel = self.capacity

        info["fuel"] = self.fuel
        info["out_of_fuel"] = False
        return self._augment(obs), reward, terminated, truncated, info


def grid_distances(taxi_env) -> np.ndarray:
    """All-pairs shortest path lengths between the 25 cells, respecting walls.

    Returns an array of shape (25, 25) indexed by ``row * 5 + col``.
    """
    n_cells = N_ROWS * N_COLS
    neighbours = [set() for _ in range(n_cells)]
    for row in range(N_ROWS):
        for col in range(N_COLS):
            state = taxi_env.encode(row, col, 0, 1)
            for action in MOVE_ACTIONS:
                _, next_state, _, _ = taxi_env.P[state][action][0]
                next_row, next_col, _, _ = taxi_env.decode(next_state)
                neighbours[row * N_COLS + col].add(next_row * N_COLS + next_col)

    dist = np.full((n_cells, n_cells), np.inf)
    for source in range(n_cells):
        dist[source, source] = 0
        frontier = [source]
        while frontier:
            next_frontier = []
            for cell in frontier:
                for nb in neighbours[cell]:
                    if dist[source, nb] == np.inf:
                        dist[source, nb] = dist[source, cell] + 1
                        next_frontier.append(nb)
            frontier = next_frontier
    return dist


ILLEGAL_ACTION_REWARD = -10
STRANDED = "stranded"  # out-of-fuel penalty = cost of being stuck until the time limit


class TaxiRewardShaping(gym.Wrapper):
    """Reward modifications for the fuel-limited Taxi.

    Independent parts, so they can be compared in an ablation:

    - ``out_of_fuel_penalty``: added when ``info["out_of_fuel"]`` is True
      (set by ``TaxiFuel``). Use 0 to disable. ``"stranded"`` charges what
      the rest of the episode would cost if the taxi stayed stuck until the
      time limit (-1 per remaining step, discounted with ``gamma``), so that
      running out of fuel never ends the per-step costs early.
    - ``illegal_action_penalty``: replaces the original -10 of a pickup or
      dropoff where it is not allowed (the taxi does nothing). ``None`` keeps
      the -10; e.g. -1 makes it cost the same as any other wasted step, so
      on-policy agents do not learn to avoid pickup/dropoff everywhere.
    - ``shaping``: potential-based reward shaping (Ng, Harada & Russell, 1999),
      ``F = gamma * phi(s') - phi(s)``, with ``phi(s) = -remaining distance``
      of the job (taxi -> passenger -> destination, or taxi -> destination once
      the passenger is on board). phi is 0 in terminal states, so the shaping
      does not change the optimal policy. ``gamma`` must match the agent's.
      Since phi <= 0, a terminal phi of 0 is a bonus for running out of fuel
      far from the goal; ``keep_potential_on_failure`` removes that bonus
      (it then acts as an extra out-of-fuel penalty proportional to distance).

    The unmodified reward is kept in ``info["original_reward"]`` so that the
    original and modified environments can be compared on the same scale.
    """

    def __init__(
        self,
        env: gym.Env,
        out_of_fuel_penalty: float | str = -20.0,
        shaping: bool = True,
        gamma: float = 0.99,
        illegal_action_penalty: float | None = None,
        keep_potential_on_failure: bool = False,
    ):
        super().__init__(env)
        self.keep_potential_on_failure = keep_potential_on_failure
        if isinstance(out_of_fuel_penalty, str) and out_of_fuel_penalty != STRANDED:
            raise ValueError(f"out_of_fuel_penalty must be a number or {STRANDED!r}")
        self.out_of_fuel_penalty = out_of_fuel_penalty
        spec = env.spec
        self.max_steps = spec.max_episode_steps if spec and spec.max_episode_steps else 200
        self._steps = 0
        self.illegal_action_penalty = illegal_action_penalty
        self.shaping = shaping
        self.gamma = gamma
        self._dist = grid_distances(env.unwrapped)
        self._locs = env.unwrapped.locs

    def potential(self, state: int) -> float:
        taxi_row, taxi_col, pass_loc, dest = self.env.unwrapped.decode(state)
        taxi_cell = taxi_row * N_COLS + taxi_col
        dest_cell = self._locs[dest][0] * N_COLS + self._locs[dest][1]
        if pass_loc == N_PASSENGER_LOCS - 1:  # passenger inside the taxi
            remaining = self._dist[taxi_cell, dest_cell]
        else:
            pass_cell = self._locs[pass_loc][0] * N_COLS + self._locs[pass_loc][1]
            remaining = self._dist[taxi_cell, pass_cell] + self._dist[pass_cell, dest_cell]
        return -float(remaining)

    def reset(self, **kwargs):
        self._steps = 0
        return self.env.reset(**kwargs)

    def stranded_cost(self) -> float:
        """Discounted cost of staying stuck (-1 per step) until the time limit."""
        remaining = max(self.max_steps - self._steps, 0)
        return -self.gamma * (1 - self.gamma**remaining) / (1 - self.gamma)

    def step(self, action):
        phi_before = self.potential(self.env.unwrapped.s)
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._steps += 1
        info["original_reward"] = reward

        # In Taxi, -10 is only given for an illegal pickup or dropoff.
        if self.illegal_action_penalty is not None and reward == ILLEGAL_ACTION_REWARD:
            reward = self.illegal_action_penalty

        if info.get("out_of_fuel", False):
            if self.out_of_fuel_penalty == STRANDED:
                reward += self.stranded_cost()
            else:
                reward += self.out_of_fuel_penalty

        if self.shaping:
            # Terminal states have potential 0; a time-limit truncation is not terminal.
            # With keep_potential_on_failure, running out of fuel keeps the potential
            # of the last state, so failing far from the goal gives no shaping bonus.
            out_of_fuel = info.get("out_of_fuel", False)
            if terminated and not (out_of_fuel and self.keep_potential_on_failure):
                phi_after = 0.0
            else:
                phi_after = self.potential(self.env.unwrapped.s)
            shaping_term = self.gamma * phi_after - phi_before
            info["shaping"] = shaping_term
            reward += shaping_term

        return obs, float(reward), terminated, truncated, info


DELIVERY_REWARD = 20


class TaxiEpisodeStats(gym.Wrapper):
    """Collect task metrics that do not depend on the reward design.

    Must be the outermost Taxi wrapper. At the end of every episode it adds
    ``info["episode_stats"]`` with:

    - ``original_return``: sum of the original Taxi rewards
    - ``delivered``: whether the passenger was dropped at the destination
    - ``out_of_fuel``: whether the episode ended with an empty tank
    - ``length``: number of steps
    - ``illegal_actions``: number of illegal pickups/dropoffs (reward -10)

    Works with the original environment too, where the reward is the original.
    """

    def reset(self, **kwargs):
        self._original_return = 0.0
        self._length = 0
        self._illegal = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        original = info.get("original_reward", reward)
        self._original_return += original
        self._length += 1
        self._illegal += int(original == -10)

        if terminated or truncated:
            info["episode_stats"] = {
                "original_return": self._original_return,
                "delivered": bool(terminated and original == DELIVERY_REWARD),
                "out_of_fuel": bool(info.get("out_of_fuel", False)),
                "length": self._length,
                "illegal_actions": self._illegal,
            }
        return obs, reward, terminated, truncated, info
