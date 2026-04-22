# PRD 3: LSTM Model Training and Performance Evaluation

## 1. Objective
Design and train a recurrent neural network using LSTM layers capable of learning the frequency characteristics of the four input signals and acting as a dynamically selectable filter.

## 2. Requirements

### 2.0 Hardware and Performance
- **Target Platform:** Optimized for **NVIDIA RTX 5080 GPU**.
- **Acceleration:** Mandatory use of **CUDA-enabled PyTorch or TensorFlow** backend.
- **Optimization:** Utilize mixed-precision training (FP16) or Tensor Cores where applicable to maximize the throughput of the RTX 5080 architecture.

### 2.1 Training Dataset
- **Volume:** Minimum of 10,000 generated sample segments (X, C) for training.
- **Split:**
    - 80% for training (8,000 samples).
    - 20% for validation/testing (2,000 samples).
- **Shuffle:** Ensure data is shuffled prior to splitting.

### 2.2 Model Architecture
- **Input Layers:** Dual-input or concatenated input representing the 10-sample signal vector and the 4-bit control vector `C`.
- **Core:** At least one LSTM layer to capture temporal dependencies.
- **Output:** Dense layer to predict the noise-free filtered sample values.

### 2.3 Visualization and Metrics
- **Loss Visualization:** Real-time or post-training plot of the Error Loss (MSE or MAE) for both training and validation sets.
- **Performance Indicators:**
    - **Mean Squared Error (MSE):** Quantify the difference between the predicted signal and the ground-truth noise-free signal.
    - **Signal-to-Noise Ratio (SNR) Improvement:** Compare the SNR of the input noisy signal vs. the LSTM-filtered output.
    - **Frequency Spectrum Analysis (FFT):** Compare the Power Spectral Density (PSD) of the output to verify the band-pass effect.
    - **Correlation Coefficient:** Measure the similarity between predicted and original noise-free signals.
