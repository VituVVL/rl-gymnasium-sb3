"""Custom wrappers for the Taxi-v4 environment."""

import gymnasium as gym
import numpy as np

N_ROWS = 5
N_COLS = 5
N_PASSENGER_LOCS = 5  # R, G, Y, B, or inside the taxi (index 4)
N_DESTINATIONS = 4  # R, G, Y, B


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
