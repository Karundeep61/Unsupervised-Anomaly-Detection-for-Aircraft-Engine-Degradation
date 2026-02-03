import numpy as np 
from typing import Dict

def create_windows(
        engine_data: Dict[int, np.ndarray],
        window_size: int,
        stride: int = 1
) -> np.ndarray:
    
    windows = []

    for engine_id, data in engine_data.items():
        num_cycles = data.shape[0]

        if num_cycles < window_size:
            continue

        for start in range(0, num_cycles - window_size + 1, stride):
            end = start + window_size
            window = data[start:end]
            windows.append(window)

        return np.asarray(windows, dtype=np.float32)
    