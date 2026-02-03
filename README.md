Unsupervised Anomaly Detection for Aircraft Engine Degradation
NASA C-MAPSS Dataset (FD001)

Overview
This project implements an unsupervised anomaly detection system for aircraft engine health monitoring using real-world sensor data from NASA’s C-MAPSS dataset. The objective is to detect early signs of engine degradation by learning what normal engine behavior looks like and identifying deviations over time, without relying on labeled failures or Remaining Useful Life (RUL) targets during training.

The system is designed with realistic predictive maintenance constraints in mind: failure labels are scarce, degradation is gradual rather than abrupt, and models must be interpretable and robust. The emphasis throughout the project is on correct problem formulation, data integrity, and system-level reasoning rather than model complexity.

Problem Statement
Aircraft engines are monitored using multiple sensors during operation. Over time, faults develop gradually before eventual failure. In real industrial environments, explicit labels for faults or failures are often unavailable, and degradation does not follow a simple classification pattern.

Instead of treating this as a supervised prediction problem, this project frames engine health monitoring as an unsupervised anomaly detection task. The core idea is to learn a representation of healthy engine behavior and to flag deviations from this learned normality as the engine degrades.

Dataset
The project uses the NASA C-MAPSS dataset (FD001), introduced by Saxena et al. (PHM 2008).

Key characteristics of the dataset include:

100 engine run-to-failure trajectories

Multivariate time-series data per engine

21 sensor measurements and 3 operational settings per cycle

Each engine starts in a healthy state and degrades until failure

No fault labels are used during training

Each engine is treated as an independent physical system, preserving the structure and realism of fleet-based monitoring.

Methodology

Overall Approach
The system is implemented as a structured pipeline in which each stage makes its assumptions explicit and preserves physical meaning in the data. The goal is not to maximize algorithmic sophistication, but to build a correct, interpretable, and extensible system that reflects real-world constraints.

At a high level, the pipeline consists of:

engine-wise data loading

early-life normalization

temporal windowing

autoencoder training on healthy data

reconstruction-based anomaly scoring

visualization and interpretation of degradation trends

Each component is intentionally simple, but carefully constrained.

Engine-wise Data Loading
The raw C-MAPSS data is provided as a single table containing measurements from multiple engines. A critical early design decision is to separate the data by engine immediately after loading.

Each engine trajectory is treated as an independent time series, reflecting the physical reality that engines do not share state or degradation history. This design prevents subtle but serious issues such as cross-engine data leakage, mixing degradation patterns between engines, or implicitly training on future information from other units.

Internally, the data is represented as a mapping from engine identifier to a multivariate time series, ensuring clean boundaries between systems and enabling scalable fleet-level analysis.

Normalization Using Early-Life Data Only
Normalization is one of the most critical steps in degradation modeling. A naive approach would normalize each engine independently or compute statistics over the full lifecycle of the engine. Both approaches are flawed: per-engine normalization removes the degradation signal itself, while full-lifecycle normalization leaks future failure information into early data.

To avoid these pitfalls, normalization statistics are computed using only early-life (healthy) operations from all engines. A fixed number of initial cycles from each engine is selected, and global mean and standard deviation values are computed across these healthy segments. These statistics are then applied to the full dataset.

This approach ensures that degradation trends are preserved, anomaly scores remain meaningful over time, and the model cannot implicitly “see the future.” In practice, this step often determines whether an anomaly detection system is trustworthy or misleading.

Temporal Windowing
Neural networks do not inherently understand temporal structure unless it is explicitly provided. Feeding individual sensor snapshots would discard valuable dynamic information.

To address this, each engine trajectory is converted into overlapping temporal windows. Each window represents a short operational history of the engine and becomes a single training or inference sample.

Key design choices include:

a window size of 30 cycles

a stride of 1 cycle to maximize data utilization

This windowing strategy allows the model to capture short-term temporal correlations, observe gradual trends rather than isolated values, and remain independent of total engine lifetime length. The resulting data structure is efficient for GPU computation and well-suited for sequence modeling.

Model Choice: Autoencoder
The core model is a fully connected autoencoder trained to reconstruct normal engine behavior. Autoencoders are well-suited to this problem because they do not require labeled anomalies and naturally provide a reconstruction-based anomaly signal.

A simple MLP-based autoencoder is chosen deliberately instead of more complex recurrent or transformer architectures. This choice prioritizes stability, interpretability, and ease of debugging while providing a strong baseline commonly used in industrial anomaly detection systems.

Each temporal window is flattened into a fixed-length vector before being passed through the network. This allows the model to learn relationships across both time and sensor dimensions without enforcing a specific temporal inductive bias.

Training Strategy
The training process is designed to reflect real-world constraints as closely as possible. The autoencoder is trained exclusively on windows extracted from early-life operation, where the engine is known to be healthy. No degradation or failure data is shown during training.

This forces the model to learn a compact representation of normal behavior rather than memorizing failure patterns. The training setup uses mean squared error as the reconstruction loss and the Adam optimizer. By construction, any increase in reconstruction error during inference indicates deviation from learned healthy behavior.

Anomaly Scoring
After training, the model is applied to windows spanning the entire engine lifecycle. For each window, an anomaly score is computed as the mean squared reconstruction error between the input and its reconstruction.

This produces a single scalar value per window that can be tracked over time. Low anomaly scores indicate behavior consistent with healthy operation, while increasing scores signal growing deviation from normality. Because the score is derived directly from reconstruction error, it remains interpretable, model-agnostic, and suitable for threshold-based alerting.

Visualization and Interpretation
Anomaly scores are plotted against engine cycles to visualize degradation trends. Across engines, the system consistently produces flat anomaly scores during early-life operation, followed by a gradual upward drift and a sharp increase as failure approaches.

This behavior aligns with physical intuition and validates the overall design of the pipeline. The resulting plots provide a clear and intuitive diagnostic signal rather than opaque predictions.

Results
The system successfully detects degradation trends without using failure labels. Anomaly score curves remain flat during healthy operation and rise as degradation progresses. This behavior is consistent across engines and demonstrates that the model has learned a meaningful representation of normal engine behavior.

Example visualizations, including anomaly score versus cycle plots, are included in the results directory.

Key Design Decisions

Unsupervised learning to reflect realistic maintenance constraints

Early-life normalization to prevent data leakage

Engine-wise processing to preserve physical independence

Temporal windowing to capture dynamic behavior

Simple, robust model architecture to prioritize correctness over complexity

Limitations

The current implementation uses FD001 only (single operating condition, single fault mode)

No explicit Remaining Useful Life prediction is performed

Threshold selection is heuristic

These limitations are intentional to maintain clarity and correctness in the baseline system.

Future Work

Extension to FD002–FD004 with condition-aware normalization

Multi-fault behavior analysis

Online or streaming inference

Adaptive thresholding strategies

Latent space analysis for deeper diagnostics

Repository Structure
The repository is organized into modular components covering data loading, preprocessing, windowing, model definition, training, and anomaly scoring. Visualization outputs are stored separately for clarity.

Takeaway
This project demonstrates how a carefully designed unsupervised machine learning system can detect engine degradation using real sensor data without labels or unrealistic assumptions. The emphasis on data integrity, system design, and interpretability reflects the requirements of real-world ML systems rather than academic prototypes.

<img width="640" height="480" alt="Figure_1" src="https://github.com/user-attachments/assets/cfa437d5-fbcb-49c0-96cd-e8125b8e40e6" />
<img width="640" height="480" alt="Figure_2" src="https://github.com/user-attachments/assets/c385ab3d-1c7a-4cec-a8fc-9a3b41d312e1" />
<img width="640" height="480" alt="Figure_3" src="https://github.com/user-attachments/assets/f8f02b08-e487-4aa0-ae52-e7e1784561c6" />


