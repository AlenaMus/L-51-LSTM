# L-51-LSTM: Band-Pass Filter AI Research

📡 **A deep learning initiative exploring the efficacy of LSTM architectures in digital signal processing (DSP) and noise rejection.**

This project demonstrates the implementation of a neural band-pass filter using Recurrent Neural Networks (RNNs). It features an interactive, real-time research dashboard optimized for high-performance training and inference on **NVIDIA RTX 5080 GPU** hardware.

---

## 🔬 Research Overview
The core objective is to evaluate how **temporal memory depth** (Sequence Length $L$) impacts an LSTM's ability to reconstruct noise-free signals from a composite, noisy mixture.

### What is $L$ (Sequence Length)?
$L$ is the number of **consecutive time-domain samples** the LSTM sees before it produces an output for that window.

- At $L=10$ with $f_s = 1000$ Hz, one input window covers $10 / 1000 = 10$ ms of signal — ten consecutive samples of the noisy composite, fed in order.
- At $L=1$ the LSTM sees a single sample at a time and has **no temporal context** across samples (its hidden state is reset every step for the purpose of comparison).

**Why it matters.** An LSTM's hidden state is the mechanism by which it accumulates evidence about the signal over time. A larger $L$ gives the hidden state more samples to average over before emitting a prediction, which is exactly the property a band-pass filter needs: a sine at the target frequency has a predictable short-term trend (neighbouring samples are correlated), whereas Gaussian noise does not. The larger the window, the more the "signal" dominates the "noise" at the LSTM's output — at the cost of latency and compute.

Concretely in this project $L$ is the `seq_length` argument in `src/dataset.py` and `src/model.py`, controlled from the CLI via `python -m src.train_entry --L 10` (or `--L 1`). Two checkpoints are produced — `lstm_filter_L10.pth` and `lstm_filter_L1.pth` — and both are loaded side-by-side in the Streamlit research dashboard so their behaviour can be compared on the same noisy input in real time.

### Key Architectures Compared
1.  **Baseline (L=10):** Utilizes a 10-sample sliding window to leverage temporal context. Acts as a learned, steerable band-pass filter.
2.  **Point-to-Point (L=1):** Operates on individual samples without historical memory. Collapses to a conditional non-linear scaler — no temporal averaging, no band-pass behaviour.

---

## 📊 Summary of Research Results
*Detailed results can be found in `LSTM_Comparison_Research_Summary.md`.*

Trained with **per-sample randomization** of amplitude ~ U(0.5, 1.5), phase ~ U(0, 2π), and noise σ ~ U(0.05, 0.40) on all 4 base frequencies (1, 3, 5, 7 Hz) — see PRD-2 §2.5.

### 📖 Metric Glossary

**MSE — Mean Squared Error** (computed in `src/train.py` via `nn.MSELoss`)
$$\mathrm{MSE} = \frac{1}{N}\sum_{i=1}^{N}\bigl(y_i - \hat{y}_i\bigr)^2$$
where $y_i$ is the clean target sine sample and $\hat{y}_i$ is the LSTM's prediction for the same sample. Lower is better — an MSE of $0$ means a perfect reconstruction of the clean signal. MSE is the raw training loss and is scale-dependent: because target amplitudes range over $[0.5, 1.5]$ in this project, an MSE of ~0.25 corresponds roughly to an RMS error of $\sqrt{0.25} = 0.5$ units, i.e. about half the typical target amplitude.

**SNR — Signal-to-Noise Ratio** (computed in `src/train.py::calculate_snr`, reported in decibels)
$$\mathrm{SNR}_\text{dB} = 10\,\log_{10}\!\left(\frac{P_\text{signal}}{P_\text{noise}}\right)$$
The project reports three SNR-related numbers per epoch:
- **SNR-in** — SNR of the *noisy input* relative to the clean target. Negative dB means noise power exceeds signal power.
- **SNR-out** — SNR of the *LSTM's output* relative to the clean target. Higher is better — it measures how close the prediction is to the clean ground truth.
- **SNR gain = SNR-out − SNR-in** — how many dB of noise the filter actually removed. Think of it as the filter's *attenuation of noise measured in dB*. `+6 dB` ≈ noise power cut by a factor of 4; `+3 dB` ≈ noise power halved. For a useful filter this must be positive.

**Stability** — a qualitative read of the output waveform (smooth sine vs. jittery chatter), visible in `results/inference_time_domain.png`.

### 📋 Comparison Table

| Metric | Architecture L=10 (Memory) | Architecture L=1 (Point) | L=10 Advantage |
| :--- | ---: | ---: | :---: |
| **Final Training MSE**    | 0.2628 | 0.2943 | **+12.0 %** lower |
| **Final Validation MSE**  | 0.2459 | 0.2943 | **+19.7 %** lower |
| **Mean Test SNR gain**    | **+5.77 dB** | **+5.14 dB** | **+0.63 dB** |
| **Inference Stability**   | Smooth sine | Jitter / chatter | Significant |

**How to read a row.** "Final Validation MSE 0.2459 vs 0.2943" means the L=10 model's predictions on unseen test data are ~16% closer on average (per-sample squared error) to the clean target than the L=1 model's. "Mean Test SNR gain +5.77 dB vs +5.14 dB" means the L=10 filter removes about 0.6 dB more noise per sample than L=1 — the L=10 output is noticeably quieter while still tracking the target.

**Conclusion:** the L=10 architecture acts as a temporal "flywheel," maintaining the oscillation momentum of the target frequency despite additive noise and the randomized amplitude/phase of the mixture components; the L=1 model is memoryless and overly sensitive to instantaneous noise spikes.

### 📈 Auto-generated Visualizations
Stored in [`results/`](results/) and regenerated on demand with:
```bash
python -m src.generate_results
```

| Plot | File | Shows |
| :--- | :--- | :--- |
| Training loss | [`results/loss_curves.png`](results/loss_curves.png) | Train/test MSE over 50 epochs for both models |
| SNR improvement | [`results/snr_gain_curves.png`](results/snr_gain_curves.png) | Test-set SNR gain (dB) per epoch |
| Final metrics | [`results/final_metrics_bars.png`](results/final_metrics_bars.png) | Side-by-side bar chart (MSE + SNR) |
| Reconstruction (time) | [`results/inference_time_domain.png`](results/inference_time_domain.png) | One noisy composite reconstructed by both models — L=1 jitter vs L=10 smoothness |
| Reconstruction (FFT) | [`results/inference_fft.png`](results/inference_fft.png) | Magnitude spectrum of the same example |
| Full table | [`results/comparison_table.md`](results/comparison_table.md) / [`results/comparison_table.csv`](results/comparison_table.csv) | Full numeric comparison including single-example inference metrics |

---

## 🚀 Features
- **Cyberpunk Dark Mode UI:** A high-contrast dashboard with neon indicators for 1Hz, 3Hz, 5Hz, and 7Hz signals.
- **Dynamic Noise Engine:** Interactive sliders to inject Gaussian noise and observe real-time model response.
- **Custom Inference Lab:** A dedicated lab for testing arbitrary frequencies (e.g., 4.2Hz) and custom "Target" steering.
- **RTX 5080 Optimization:** CUDA-enabled training and inference using PyTorch for sub-millisecond responsiveness.
- **Modular Source Code:** Clean, decoupled modules in `src/` (all files < 150 LOC).

---

## 🛠️ Installation & Setup

### 1. Requirements
- Python 3.10+
- NVIDIA GPU (RTX 5080 recommended) with CUDA support.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Research App
```bash
streamlit run app.py
```

### 4. (Optional) Retrain Checkpoints
```bash
python -m src.train_entry --L 10 --epochs 50   # produces lstm_filter_L10.pth
python -m src.train_entry --L 1  --epochs 50   # produces lstm_filter_L1.pth
```

---

## 🧭 User Guide — Running & Testing the App

### A. Launch the Streamlit dashboard
```bash
cd C:\AIDevelopmentCourse\L-51-LSTM
streamlit run app.py
```
The app opens at `http://localhost:8501`.

### B. What to try in the UI

**Tab 1 — Standard Signal Hub**
1. In the left sidebar, enable **"Show Research Dashboard"**.
2. For each of the 4 signals (SIN 1…SIN 4), drag the **Noise σ** slider to ~0.2–0.3, set different amplitudes (e.g. 1.0 / 1.4 / 0.7 / 1.2) and non-zero phases (e.g. 0 / 0.5 / 1.0 / 2.0). This exercises the amp / phase / noise axes that the retrained model now handles.
3. Scroll down to see:
    - **Training loss curve** — L=10 vs L=1
    - **SNR improvement over epochs** — both checkpoints
    - **FFT magnitude spectrum** — target frequency peak vs. suppressed noise floor
    - **Per-signal MSE + SNR-gain** numbers

**Tab 2 — Custom Inference Lab**
- Pick `Custom Freq = 3.0 Hz`, `Target = SIN 2 (3 Hz)` → L=10 should reconstruct a clean sine; L=1 should show visible jitter.
- Pick `Custom Freq = 4.2 Hz`, `Target = SIN 2 (3 Hz)` → target ≠ input freq, so both models should output ~flat (nothing to reconstruct).
- Increase the custom noise σ to 0.5+ → the L=10 flywheel effect becomes more visible.

### C. Quick CLI sanity checks
```bash
# Dataset + randomization unit tests
python -m src.test_dataset

# 2-epoch training smoke test (fast — validates the full pipeline)
python -m src.train_entry --L 10 --epochs 2 --items 500
```

### D. Expected behaviors to confirm the fixes

| What to look for                                              | Confirms                       |
| :------------------------------------------------------------ | :----------------------------- |
| `test_dataset` prints amplitude spread with `std > 0.05`      | PRD-2 §2.5 randomization live  |
| Training log shows `SNR_in → SNR_out (gain +X dB)` per epoch  | SNR metric wired into train.py |
| Dashboard FFT plot shows a clear peak at the target frequency | FFT/PSD verification live      |
| L=1 output visibly jitters while L=10 is smooth               | Temporal-memory flywheel       |
| Each filtered signal shows a `SNR gain +X.XX dB` metric       | Real-time SNR dashboard live   |

### E. Troubleshooting

- **App starts but no predictions are plotted.** Ensure both `lstm_filter_L10.pth` and `lstm_filter_L1.pth` exist in the project root. Regenerate with the commands in step 4 above.
- **`CUDA not available`.** The code falls back to CPU automatically; training will just run slower. Verify with `python -c "import torch; print(torch.cuda.is_available())"`.
- **`UnpicklingError` on load.** You are loading an old pre-fix checkpoint. Retrain with `python -m src.train_entry --L 10` (and `--L 1`) to regenerate.
- **Port 8501 already in use.** Launch with `streamlit run app.py --server.port 8502`.

---

## 📂 Project Structure
- `src/main.py`: Main Streamlit application orchestrator.
- `src/signal_generator.py`: Core DSP logic for sine wave and noise synthesis.
- `src/dataset.py`: PyTorch data loader with dynamic sequence length $L$.
- `src/model.py`: LSTM architecture with dual-input (Signal + Control Vector $C$).
- `src/inference.py`: Real-time signal reconstruction and prediction pipeline.
- `src/plotting.py`: High-fidelity Plotly time-series visualizations.
- `tasks/`: Granular implementation checklists (800+ tasks).

---

## 📡 Control Vector (C) Definition
The model uses a 4-bit binary vector $C$ to select the filtering target:
- `[1, 0, 0, 0]` -> Filter for 1 Hz
- `[0, 1, 0, 0]` -> Filter for 3 Hz
- `[0, 0, 1, 0]` -> Filter for 5 Hz
- `[0, 0, 0, 1]` -> Filter for 7 Hz

---

## 📜 License
AI Research Project - 2026.
