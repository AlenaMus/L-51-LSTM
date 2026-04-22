import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from src.constants import CONFIGS, NUM_SAMPLES, FS, SEQ_LENGTH


DEFAULT_AMP_RANGE = (0.5, 1.5)
DEFAULT_PHASE_RANGE = (0.0, 2 * np.pi)
DEFAULT_NOISE_STD_RANGE = (0.05, 0.4)


class SignalDataset(Dataset):
    """
    On-the-fly signal dataset. Each sample is synthesized independently with randomized
    amplitude, phase, and noise_std for every one of the 4 base frequencies, fulfilling
    PRD-2 §2.5. A sample is either an individual noisy signal (50%) or a noisy mixture
    of all 4 base frequencies (50%). The LSTM must recover the clean target signal
    selected by the one-hot control vector C.
    """

    def __init__(
        self,
        base_freqs=None,
        fs=FS,
        seq_length=SEQ_LENGTH,
        num_items=10000,
        amp_range=DEFAULT_AMP_RANGE,
        phase_range=DEFAULT_PHASE_RANGE,
        noise_std_range=DEFAULT_NOISE_STD_RANGE,
        mixture_prob=0.5,
        total_samples=NUM_SAMPLES,
    ):
        self.base_freqs = base_freqs or [c["default_freq"] for c in CONFIGS]
        self.num_freqs = len(self.base_freqs)
        self.fs = fs
        self.seq_length = seq_length
        self.num_items = num_items
        self.amp_range = amp_range
        self.phase_range = phase_range
        self.noise_std_range = noise_std_range
        self.mixture_prob = mixture_prob
        self.total_samples = total_samples

    def __len__(self):
        return self.num_items

    def _sample_params(self):
        amp = np.random.uniform(*self.amp_range)
        phase = np.random.uniform(*self.phase_range)
        noise_std = np.random.uniform(*self.noise_std_range)
        return amp, phase, noise_std

    def __getitem__(self, idx):
        target_idx = np.random.randint(self.num_freqs)
        target_freq = self.base_freqs[target_idx]

        max_start = self.total_samples - self.seq_length
        start = np.random.randint(0, max_start)
        t = (start + np.arange(self.seq_length)) / self.fs

        amp_t, phase_t, noise_std_t = self._sample_params()
        clean_target = amp_t * np.sin(2 * np.pi * target_freq * t + phase_t)

        use_mixture = np.random.rand() < self.mixture_prob

        if use_mixture:
            x_window = np.zeros(self.seq_length, dtype=np.float32)
            for i, f in enumerate(self.base_freqs):
                if i == target_idx:
                    comp_clean = clean_target
                    noise_std_i = noise_std_t
                else:
                    amp_i, phase_i, noise_std_i = self._sample_params()
                    comp_clean = amp_i * np.sin(2 * np.pi * f * t + phase_i)
                noise_i = np.random.normal(0.0, noise_std_i, self.seq_length)
                x_window = x_window + comp_clean + noise_i
        else:
            noise = np.random.normal(0.0, noise_std_t, self.seq_length)
            x_window = clean_target + noise

        c_vector = np.zeros(self.num_freqs, dtype=np.float32)
        c_vector[target_idx] = 1.0

        x_tensor = torch.tensor(x_window, dtype=torch.float32).unsqueeze(-1)
        c_tensor = torch.tensor(c_vector, dtype=torch.float32)
        y_tensor = torch.tensor(clean_target, dtype=torch.float32).unsqueeze(-1)

        return x_tensor, c_tensor, y_tensor


def prepare_data_loaders(
    seq_length=SEQ_LENGTH,
    batch_size=64,
    num_total=10000,
    train_frac=0.8,
    **dataset_kwargs,
):
    """Return train/test DataLoaders backed by the on-the-fly randomized dataset."""
    train_items = int(train_frac * num_total)
    test_items = num_total - train_items

    train_set = SignalDataset(seq_length=seq_length, num_items=train_items, **dataset_kwargs)
    test_set = SignalDataset(seq_length=seq_length, num_items=test_items, **dataset_kwargs)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
