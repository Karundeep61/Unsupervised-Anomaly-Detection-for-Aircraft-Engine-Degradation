from pathlib import Path

# -------------------------
# Data loading
# -------------------------
from src.data_loader import NasaCMAPSSLoader

data_dir = Path(r"D:\Git\vscodeAI\HPC\data\raw")

loader = NasaCMAPSSLoader(data_dir)
train_data = loader.load_dataset("train_FD001.txt")

print("Number of engines:", len(train_data))
print("Engine 1 shape:", train_data[1].shape)


# -------------------------
# Preprocessing / Normalization
# -------------------------
from src import preprocessing
from src.preprocessing import Normalizer

# Explicitly verify which file is imported
print("Using preprocessing from:", preprocessing.__file__)

normalizer = Normalizer()

# Fit + transform using early-life data
norm_data = normalizer.fit_transform(
    engine_data=train_data,
    n_normal_cycles=30
)

# Sanity checks
print("First 5 feature means (engine 1):",
      norm_data[1][:30].mean(axis=0)[:5])

print("First 5 feature stds (engine 1):",
      norm_data[1][:30].std(axis=0)[:5])


from src.windowing import create_windows

X = create_windows(
    engine_data=norm_data,
    window_size=30,
    stride=1
)

print("Windowed data shape:", X.shape)

import torch
from src.model import MLPAutoencoder

# Convert windowed data to torch tensor
X_tensor = torch.from_numpy(X)

model = MLPAutoencoder(
    window_size=30,
    num_features=24,
    latent_dim=16
)

with torch.no_grad():
    recon = model(X_tensor[:8])

print("Input shape:", X_tensor[:8].shape)
print("Reconstruction shape:", recon.shape)


# ---------------------------------
# Prepare NORMAL windows only
# ---------------------------------
n_normal_cycles = 30

normal_engine_data = {
    engine_id: data[:n_normal_cycles]
    for engine_id, data in norm_data.items()
}

from src.windowing import create_windows

X_train = create_windows(
    engine_data=normal_engine_data,
    window_size=30,
    stride=1
)

print("Training windows shape:", X_train.shape)


from src.model import MLPAutoencoder
from src.train import train_autoencoder

model = MLPAutoencoder(
    window_size=30,
    num_features=24,
    latent_dim=16
)

model = train_autoencoder(
    model=model,
    train_windows=X_train,
    num_epochs=50,
    batch_size=64,
    learning_rate=1e-3
)


from src.anomaly import compute_anomaly_scores

scores = compute_anomaly_scores(model, X)

print("Anomaly scores shape:", scores.shape)
print("First 10 anomaly scores:", scores[:10])
print("Last 10 anomaly scores:", scores[-10:])

import matplotlib.pyplot as plt
import numpy as np

# X contains all windows (from all engines)
# scores contains anomaly score per window

plt.figure()
plt.plot(scores)
plt.xlabel("Window index")
plt.ylabel("Anomaly score (reconstruction error)")
plt.title("Anomaly Score Across All Windows")
plt.show()


engine_id = 1
engine_data = norm_data[engine_id]

# Create windows for this engine only
engine_windows = create_windows(
    {engine_id: engine_data},
    window_size=30,
    stride=1
)

engine_scores = compute_anomaly_scores(model, engine_windows)

cycles = np.arange(
    30, 30 + len(engine_scores)
)

plt.figure()
plt.plot(cycles, engine_scores)
plt.xlabel("Engine cycle")
plt.ylabel("Anomaly score")
plt.title(f"Engine {engine_id} Anomaly Score vs Cycle")
plt.show()


threshold = scores.mean() + 3 * scores.std()

plt.figure()
plt.plot(cycles, engine_scores, label="Anomaly score")
plt.axhline(threshold, linestyle="--", label="Threshold")
plt.xlabel("Engine cycle")
plt.ylabel("Anomaly score")
plt.title(f"Engine {engine_id} Anomaly Detection")
plt.legend()
plt.show()
