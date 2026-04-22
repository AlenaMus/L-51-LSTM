# PRD 4: LSTM Dynamic Filtering and Inference UI

## 1. Objective
Enable users to interactively filter noisy and composite signals using the trained LSTM model. This demonstrates the model's capability as a selective band-pass filter.

## 2. Requirements

### 2.1 Inference Integration
- The application must load the trained LSTM model weights.
- It must accept real-time input from the interactive signal generators defined in PRD 1.

### 2.2 Dynamic Filtering UI
- **Input Selection:** User chooses one of the 4 original signals or the summarized (composite) signal.
- **Noise Injection:** User can adjust noise levels dynamically (see PRD 1).
- **Filter Selector:** User selects which frequency component to filter for (1Hz, 3Hz, 5Hz, or 7Hz). This choice generates the 4-bit control vector `C`.
- **Inference Pipeline:**
    - Segment input signal into 10-sample windows.
    - Pass windows and control vector to the LSTM model.
    - Concatenate and reconstruct the filtered output signal.

### 2.3 Visualization
- **Multi-Plot Analysis:** Display a synchronized dashboard showing:
    - **Noisy Input Signal:** The raw signal being fed to the model.
    - **LSTM Filtered Output:** The model's prediction of the noise-free signal for the selected frequency.
    - **Ground-Truth Target:** The actual noise-free signal for the selected frequency (for comparison).
- **Residual Visualization:** Plot the difference (error) between the filtered output and the ground-truth target.
- **SNR Dashboard:** Real-time display of the input SNR vs. output SNR to quantify filtering performance.
