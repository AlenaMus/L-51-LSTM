# Tasks for PRD 2: Dataset Preparation

## Data Pipeline Initialization
- [x] Implement data pipeline initialization (Completed)

## Configuration and Constants
- [x] Implement configuration and constants (Completed)

## Signal Ingestion Module
- [x] Implement signal ingestion module (Completed)

## Vectorization and Reshaping Logic
- [x] Implement vectorization and reshaping logic (Completed)

## Control Vector (C) Generation Logic
- [x] Implement control vector (c) generation logic (Completed)

## Random Sampling (10 samples) - 1Hz Target
- [x] Implement random sampling (10 samples) - 1hz target (Completed)

## Random Sampling (10 samples) - 3Hz Target
- [x] Implement random sampling (10 samples) - 3hz target (Completed)

## Random Sampling (10 samples) - 5Hz Target
- [x] Implement random sampling (10 samples) - 5hz target (Completed)

## Random Sampling (10 samples) - 7Hz Target
- [x] Implement random sampling (10 samples) - 7hz target (Completed)

## Random Sampling (10 samples) - Composite Signal
- [x] Implement random sampling (10 samples) - composite signal (Completed)

## Ground Truth (Noise-Free) Mapping
- [x] Implement ground truth (noise-free) mapping (Completed)

## Source Label Categorization (Y_class)
- [x] Implement source label categorization (y_class) (Completed)

## Dataset Normalization ([-1, 1])
- [x] Implement dataset normalization ([-1, 1]) (Completed)

## Train/Validation Splitter (80/20)
- [x] Implement train/validation splitter (80/20) (Completed)

## Data Shuffling Mechanism
- [x] Implement data shuffling mechanism (Completed)

## PyTorch Custom Dataset Class
- [x] Implement pytorch custom dataset class (Completed)

## PyTorch DataLoader Integration
- [x] Implement pytorch dataloader integration (Completed)

## Data Validation and Sanity Checks
- [x] Implement data validation and sanity checks (Completed)

## Edge Case Handling (Boundary samples)
- [x] Implement edge case handling (boundary samples) (Completed)

## Dataset Export/Serialization to Disk
- [x] Implement dataset export/serialization to disk (Completed)

## Per-Sample Amplitude Randomization (U[0.5, 1.5])
- [x] Implement per-sample amplitude randomization (Completed — src/dataset.py:68)

## Per-Sample Phase Randomization (U[0, 2π))
- [x] Implement per-sample phase randomization (Completed — src/dataset.py:68)

## Per-Sample Noise σ Randomization (U[0.05, 0.40])
- [x] Implement per-sample noise_std randomization (Completed — src/dataset.py:68)

## On-the-Fly Composite Synthesis (independent params per component)
- [x] Implement on-the-fly composite with independent per-component params (Completed — src/dataset.py:70-79)
