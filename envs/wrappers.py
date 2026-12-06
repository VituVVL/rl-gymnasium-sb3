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


class TaxiFuel(gym.Wrapper):
    """Limited fuel with an automatic refuelling station.

    - Every movement action (south/north/east/west) uses one unit of fuel,
      even when the taxi bumps into a wall. Pickup and dropoff are free.
    - Moving onto the station cell refills the tank to ``capacity``.
    - Trying to move with an empty tank ends the episode (terminated=True,
      ``info["out_of_fuel"] = True``). The reward is not changed here.
    - The remaining fuel, scaled to [0, 1], is appended to the observation,
      so this wrapper must be applied on top of a Box observation
      (e.g. ``TaxiFeatureObservation``).
    """

    def __init__(self, env: gym.Env, capacity: int = 8, station: tuple[int, int] = (2, 2)):
        super().__init__(env)
        if not isinstance(env.observation_space, gym.spaces.Box):
            raise TypeError("TaxiFuel needs a Box observation; wrap with TaxiFeatureObservation first.")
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
