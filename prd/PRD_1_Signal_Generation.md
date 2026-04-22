# PRD 1: Signal Generation and Interactive Visualization

## 1. Objective
Generate a robust synthetic dataset consisting of four primary sine wave signals with varying frequencies, amplitudes, and noise levels. Provide an interactive UI for users to manipulate signal properties and visualize real-time effects.

## 2. Requirements

### 2.1 Signal Generation
- **Base Signals:** Generate four distinct sine waves:
    - Signal 1: 1 Hz
    - Signal 2: 3 Hz
    - Signal 3: 5 Hz
    - Signal 4: 7 Hz
- **Sampling Rate:** Fixed at 1,000 samples per second (1 kHz).
- **Default Properties:**
    - Amplitude: 1.0
    - Phase: 0.0 radians
- **Composite Signal:** Sum the four base signals into a single "Summarized Signal".
- **Normalization:** The composite signal must be normalized to stay within the range `[-1.0, 1.0]`.

### 2.2 Noise Modeling
- **Noise Type:** Additive Gaussian or uniform white noise.
- **Noise Rate:** Range from 0.0% to 0.5% of the signal's maximum amplitude.
- **Dynamic Noise:** For each of the 4 signals, generate a "Noisy" variant.
- **Noise Amplitude Control:** Noise source amplitude range: 0.8 to 1.2.
- **Integration:** The composite signal must dynamically update when the noise levels of any component signal change.

### 2.3 Interactive Visualization (Cyberpunk/Dark Mode Theme)
- **Layout Structure:**
    - **Header Section:** Four control cards (Sin 1 to Sin 4) with color-coded indicators (Blue, Orange, Green, Purple).
    - **Control Cards:** Each card contains sliders for:
        - Frequency (Hz)
        - Phase (rad)
        - Amplitude
        - Noise σ (standard deviation)
    - **Global Settings:** Sliders for Sample Rate (Fs) and Number of Cycles (N Cycles).
    - **Selection Toggles:** 
        - "Combine into Mixed Signal" (Checkboxes for Sin 1-4).
        - "Apply Bandpass Filter" (Checkboxes for target frequencies).
- **Plotting Dashboard (Stacked Layout):**
    - **Individual Sinusoids:** Multi-line plot showing all active pure signals in their respective colors.
    - **Combined Signal - Clean:** Plot of the noise-free sum.
    - **Combined Signal - With Noise:** Plot of the sum with additive noise.
    - **Extracted Frequencies:** Bandpass filter output overlaying the predicted signal on the target ground truth.
- **Responsiveness:** UI must reflect changes instantly using a framework like Streamlit or Dash for real-time reactivity.
