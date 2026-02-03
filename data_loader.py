import numpy as np
from pathlib import Path
from typing import Dict


class NasaCMAPSSLoader:
    """
    Data loader for NASA C-MAPSS turbofan engine datasets.
    """

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)

        # Column indices (0-based)
        self.unit_col = 0
        self.time_col = 1
        self.op_setting_cols = [2, 3, 4]
        self.sensor_cols = list(range(5, 26))

    def load_dataset(self, filename: str) -> Dict[int, np.ndarray]:
        """
        Load a C-MAPSS dataset file and return per-engine time series.

        Returns:
            Dict[int, np.ndarray]:
                key   -> engine unit number
                value -> array of shape (timesteps, features)
        """
        file_path = self.data_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        raw_data = np.loadtxt(file_path)

        engine_data: Dict[int, list] = {}

        for row in raw_data:
            unit = int(row[self.unit_col])

            features = np.concatenate([
                row[self.op_setting_cols],
                row[self.sensor_cols]
            ])

            if unit not in engine_data:
                engine_data[unit] = []

            engine_data[unit].append(features)

        # Convert lists to numpy arrays
        for unit in engine_data:
            engine_data[unit] = np.asarray(engine_data[unit], dtype=np.float32)

        return engine_data
