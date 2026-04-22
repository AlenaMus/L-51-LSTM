import numpy as np
from src.dataset import SignalDataset, prepare_data_loaders
from src.constants import SEQ_LENGTH


def test_dataset_generation():
    print("--- Testing Dataset Generation ---")
    dataset = SignalDataset(seq_length=SEQ_LENGTH, num_items=100)

    x, c, y = dataset[0]
    print(f"X shape: {x.shape} (Expected: ({SEQ_LENGTH}, 1))")
    print(f"C shape: {c.shape} (Expected: (4,))")
    print(f"y shape: {y.shape} (Expected: ({SEQ_LENGTH}, 1))")

    assert x.shape == (SEQ_LENGTH, 1)
    assert c.shape == (4,)
    assert y.shape == (SEQ_LENGTH, 1)
    assert float(c.sum()) == 1.0, "Control vector must be one-hot"

    print("Sample C vector:", c.numpy())
    print("Dataset single-item test PASSED.")


def test_dataset_randomization():
    print("--- Testing Parameter Randomization ---")
    ds = SignalDataset(seq_length=10, num_items=500)
    amps = []
    for i in range(300):
        _, _, y = ds[i]
        amps.append(float(y.abs().max()))
    amps = np.array(amps)
    print(f"Amplitude spread over 300 samples: min={amps.min():.3f}, max={amps.max():.3f}, std={amps.std():.3f}")
    assert amps.std() > 0.05, "Amplitudes should vary across samples (randomization check)"
    print("Randomization test PASSED.")


def test_loaders():
    print("--- Testing DataLoader shapes ---")
    for L in (1, 10):
        tl, vl = prepare_data_loaders(seq_length=L, batch_size=8, num_total=40)
        x, c, y = next(iter(tl))
        assert x.shape == (8, L, 1), f"x shape mismatch for L={L}: got {x.shape}"
        assert c.shape == (8, 4)
        assert y.shape == (8, L, 1)
        print(f"L={L}: OK (x {x.shape}, c {c.shape}, y {y.shape})")
    print("Loader test PASSED.")


if __name__ == "__main__":
    test_dataset_generation()
    test_dataset_randomization()
    test_loaders()
