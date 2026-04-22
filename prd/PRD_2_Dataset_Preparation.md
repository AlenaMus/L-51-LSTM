# PRD 2: Dataset Preparation for LSTM Training

## 1. Objective
Transform the generated signals into a high-quality dataset suitable for supervised training of an LSTM-based band-pass filter. The dataset must include feature vectors, control indicators, and ground-truth labels.

## 2. Requirements

### 2.1 Signal Vectorization
- **Sample Length:** Each signal must be converted to a vector containing exactly 10,000 samples (representing 10 seconds of data at a 1 kHz sampling rate).

### 2.2 Input Data Structure
- **Vector Input (X1):** A sub-vector consisting of 10 random, contiguous samples extracted from one of the four noisy signals or the summarized noisy signal.
- **Control Vector (C):** A 4-bit binary vector `[b1, b2, b3, b4]` representing the desired filter target:
    - `[1, 0, 0, 0]` = Filter for 1 Hz
    - `[0, 1, 0, 0]` = Filter for 3 Hz
    - `[0, 0, 1, 0]` = Filter for 5 Hz
    - `[0, 0, 0, 1]` = Filter for 7 Hz
- **Source Label (Y_class):** A categorical label indicating the actual ground-truth source of the samples (1Hz, 3Hz, 5Hz, or 7Hz).
- **Ground Truth Target (Y_val):** The noise-free version of the corresponding 10 samples for the target signal indicated by `C`.

### 2.3 Generation Capability
- **Summarized Signal Input:** The system must be capable of generating input batches from the *summarized* noisy signal. This is critical for the "band-pass" filtering capability where the LSTM must extract one specific frequency from a mix.

### 2.4 Data Pipeline
- Implement a data loader that can dynamically generate training batches containing a mix of single-signal samples and composite-signal samples.
- Ensure all data is normalized and reshaped for LSTM input (Samples, Timesteps, Features).

### 2.5 Training-Time Parameter Randomization
Each training sample must be synthesized independently with per-sample randomization of:
- **amplitude** ~ U(0.5, 1.5)
- **phase** ~ U(0, 2π)
- **noise_std** ~ U(0.05, 0.40)
applied independently to each of the 4 base frequencies (1, 3, 5, 7 Hz) before composition.

**Rationale:** the LSTM must generalize to the amplitude / phase / noise variation exposed by the inference UI sliders. Without per-sample randomization the model only learns frequency selection and generalization on the other three axes is undefined.

**Implementation:** `SignalDataset.__getitem__` in `src/dataset.py` samples (amp, phase, noise_std) for the target frequency and, when producing a mixture, independently for each of the other three contributing frequencies. The ground-truth target `y` is the clean sine at the randomized (amp, phase) of the target frequency — not a pre-generated fixed waveform.
