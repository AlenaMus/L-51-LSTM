import numpy as np

class SignalGenerator:
    def __init__(self, fs=1000, n_cycles=5, lowest_freq=1.0):
        self.fs = fs
        self.duration = n_cycles / lowest_freq
        self.t = np.linspace(0, self.duration, int(self.fs * self.duration), endpoint=False)
        
    def generate_sine(self, freq, amplitude=1.0, phase=0.0):
        """Generates a pure sine wave."""
        return amplitude * np.sin(2 * np.pi * freq * self.t + phase)
        
    def add_noise(self, signal, noise_std, noise_amp_multiplier=1.0):
        """Adds Gaussian noise to a signal."""
        if noise_std == 0.0:
            return signal
        noise = np.random.normal(0, noise_std, size=len(signal)) * noise_amp_multiplier
        return signal + noise
        
    def combine_signals(self, signals, normalize=False):
        """
        Sums multiple signals. By default returns the raw sum — this matches the
        training pipeline (SignalDataset, PRD-2 §2.5) which also does not normalize
        composite mixtures. Pass normalize=True to force [-1, 1] scaling for display.
        """
        if not signals:
            return np.zeros_like(self.t)

        summary = np.sum(signals, axis=0)
        if normalize:
            max_val = np.max(np.abs(summary))
            if max_val > 0:
                summary = summary / max_val
        return summary
