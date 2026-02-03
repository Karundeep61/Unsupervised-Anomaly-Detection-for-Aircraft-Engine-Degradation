import numpy as np
from typing import Dict


class Normalizer:
    """
    Feature-wise normalizer using statistics computed from
    early-life (healthy) engine data only.
    """

    def __init__(self, eps: float = 1e-8):
        self._mean = None
        self._std = None
        self.eps = eps

    def fit(self, engine_data: Dict[int, np.ndarray], n_normal_cycles: int):
        """
        Compute global mean and std using early-life data only.
        """
        normal_samples = []

        for engine_id, data in engine_data.items():
            if data.shape[0] < n_normal_cycles:
                raise ValueError(
                    f"Engine {engine_id} has fewer than "
                    f"{n_normal_cycles} cycles."
                )

            normal_samples.append(data[:n_normal_cycles])

        normal_samples = np.vstack(normal_samples)

        self._mean = normal_samples.mean(axis=0)
        self._std = normal_samples.std(axis=0)

        # Hard safety check
        assert self._mean is not None
        assert self._std is not None

        return self

    def transform(self, engine_data: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        """
        Apply normalization to engine-wise data.
        """
        if self._mean is None or self._std is None:
            raise RuntimeError("Normalizer must be fitted before transform().")

        normalized_data = {}

        for engine_id, data in engine_data.items():
            normalized_data[engine_id] = (
                (data - self._mean) / (self._std + self.eps)
            ).astype(np.float32)

        return normalized_data

    def fit_transform(
        self,
        engine_data: Dict[int, np.ndarray],
        n_normal_cycles: int
    ) -> Dict[int, np.ndarray]:
        self.fit(engine_data, n_normal_cycles)
        return self.transform(engine_data)
