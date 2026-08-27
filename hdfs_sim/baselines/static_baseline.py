import numpy as np

class StaticBaseline:

    def __init__(self, num_files: int, replication_factor: int=3):
        self.num_files = num_files
        self.replication_factor = replication_factor

    def predict(self, observation: np.ndarray, state=None, episode_start=None, deterministic=True):
        action = np.full(self.num_files, self.replication_factor, dtype=np.int64)
        return (action, None)