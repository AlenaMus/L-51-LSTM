# PRD 5: LSTM Architecture Comparison Research (L=10 vs L=1)

## 1. Objective
Conduct a comparative analysis between two LSTM configurations to evaluate the impact of temporal sequence length ($L$) on band-pass filtering performance. The goal is to empirically prove how memory depth affects noise rejection and signal reconstruction.

## 2. Research Requirements

### 2.1 Experimental Setup
- **Baseline Model (M10):** LSTM trained with sequence length $L=10$.
- **Experimental Model (M1):** LSTM trained with sequence length $L=1$ (effectively reducing temporal context to a single point).
- **Control Variables:** Both models must use identical:
    - Hidden layer size (e.g., 64 units).
    - Optimizer (Adam) and Learning Rate.
    - Dataset source (same 10,000 sample base signals).
    - GPU acceleration (NVIDIA RTX 5080).

### 2.2 Comparative Data Pipeline
- The data loader must support a dynamic `L` parameter.
- **M10 Data:** Reshape input to `(Batch, 10, Features)`.
- **M1 Data:** Reshape input to `(Batch, 1, Features)`.

### 2.3 Evaluation & Visualization
- **Dual Loss Curves:** Plot Training and Validation Loss for both $L=10$ and $L=1$ on a single interactive chart for direct comparison.
- **Performance Benchmarks:**
    - **Reconstruction Accuracy:** Compare MSE for both models.
    - **SNR Gain:** Measure which model provides higher Signal-to-Noise Ratio improvement.
    - **Phase Shift Analysis:** Evaluate if $L=1$ introduces more phase lag or jitter compared to $L=10$.
- **Interactive Comparison UI:**
    - Add a toggle in the UI to switch between the $L=10$ and $L=1$ models for real-time filtering.
    - Display "Live Comparison" plots showing the original noisy signal vs. $L=10$ output vs. $L=1$ output.
