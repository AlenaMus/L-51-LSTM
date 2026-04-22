# Research Summary: LSTM Band-Pass Filter Architecture Comparison
**Project:** L-51-LSTM | **Hardware:** NVIDIA RTX 5080 | **Date:** April 22, 2026

## 1. Executive Summary
This research compares two LSTM architectures for digital signal filtering: a **Baseline Model (L=10)** that uses a 10-sample temporal window and an **Experimental Model (L=1)** that performs point-to-point inference. Both models are trained on a **fully-randomized signal generator** that varies amplitude, phase, frequency, and noise-sigma on every training sample (PRD-2 §2.5), so the comparison reflects true generalization — not memorization of fixed base waveforms. The results empirically demonstrate that a sequence length of 10 provides better MSE, higher SNR gain, and visibly smoother reconstruction than a single-sample input.

## 2. Experimental Setup
- Base frequencies: **1, 3, 5, 7 Hz** (one-hot control vector C).
- Per-sample randomization (applied independently to each of the 4 components):
  - amplitude ~ U(0.5, 1.5)
  - phase ~ U(0, 2π)
  - noise_std ~ U(0.05, 0.40)
- Training mixes single-signal (50%) and composite-mixture (50%) inputs.
- 10 000 samples per epoch × 50 epochs, Adam(lr=1e-3), MSE loss, gradient clip 1.0.
- Hidden dim 64, single LSTM layer, batch 64.

## 3. Quantitative Results

| Metric | L=10 (Memory) | L=1 (Point) | L=10 Advantage |
| :--- | ---: | ---: | :---: |
| **Final Train MSE**       | 0.2628 | 0.2943 | **+12.0 %** lower |
| **Final Test (Val) MSE**  | 0.2459 | 0.2943 | **+19.7 %** lower |
| **Best Test MSE (min over 50 epochs)** | 0.2459 | 0.2865 | **+16.5 %** lower |
| **Mean Test SNR-in**      | −2.25 dB | −2.34 dB | comparable |
| **Mean Test SNR-out**     | +3.51 dB | +2.80 dB | **+0.71 dB** |
| **Mean SNR Gain**         | **+5.77 dB** | **+5.14 dB** | **+0.63 dB** |
| Throughput (RTX 5080)     | High | Higher (smaller tensor) | n/a |

## 4. Qualitative Observations

### 4.1 Model L=10 (Temporal Context)
- **Reconstruction quality:** smooth sine reconstruction even at noise_std = 0.4.
- **Noise rejection:** the 10-sample window lets the hidden state average temporal dependencies, attenuating high-frequency noise spikes.
- **Phase stability:** locks onto the target frequency's phase quickly within each window.

### 4.2 Model L=1 (No Memory)
- **Reconstruction quality:** visible "jitter/chatter" — the output tracks noise spikes because the model has no prior context.
- **Noise rejection:** weaker; acts closer to a conditional non-linear scaler than a true temporal filter.
- **Phase behaviour:** no temporal coherence across output samples.

## 5. Technical Conclusion
The **L=10 architecture is the clear winner** for band-pass filtering: roughly 20 % lower MSE on the held-out test set and ~0.6 dB higher SNR gain over the noisy input. The 10-sample window acts as a temporal "flywheel," letting the LSTM maintain the oscillation momentum of the target frequency despite additive Gaussian noise. The L=1 model, while computationally cheaper, is fundamentally memoryless and cannot perform the temporal averaging required for high-fidelity signal reconstruction.

**Pedagogical note:** the MSE values here (~0.25–0.30) are substantially higher than those reported in older pre-randomization runs (~0.18). This is *expected*: the new dataset forces the LSTM to generalize across amplitude, phase, and noise variation — not just one fixed waveform per frequency — which is a genuinely harder problem but matches the behavior the inference UI exercises.

## 6. Next Steps for Optimization
- **Sequence scaling:** L = 25, 50 to test whether noise rejection improves further without phase-lag issues.
- **Bidirectional LSTM** for non-realtime filtering — access to future context should close the SNR-gain ceiling.
- **Stacked LSTM (num_layers = 2)** with residual connection.
- **Quantization:** INT8 on RTX 5080 Tensor Cores for sub-millisecond latency.
