import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.model import LSTMFilter
from src.constants import SEQ_LENGTH


def calculate_snr(signal, noise):
    """Calculates SNR in dB."""
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power <= 0:
        return float("inf")
    if signal_power <= 0:
        return float("-inf")
    return 10.0 * np.log10(signal_power / noise_power)


def _epoch_snr_gain(x, y, pred):
    """
    SNR improvement (dB) between input (noisy) and prediction vs. clean target y.
    Positive => the model increased SNR relative to the raw noisy input.
    """
    x_np = x.detach().cpu().numpy().reshape(-1)
    y_np = y.detach().cpu().numpy().reshape(-1)
    p_np = pred.detach().cpu().numpy().reshape(-1)
    snr_in = calculate_snr(y_np, x_np - y_np)
    snr_out = calculate_snr(y_np, p_np - y_np)
    return snr_out - snr_in, snr_in, snr_out


def train_model(train_loader, test_loader, epochs=50, lr=0.001, hidden_dim=64, grad_clip=1.0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = LSTMFilter(hidden_dim=hidden_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_loss": [],
        "test_loss": [],
        "train_snr_gain": [],
        "test_snr_gain": [],
        "test_snr_in": [],
        "test_snr_out": [],
    }

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_snr_gain = 0.0
        n_train = 0
        for x, c, y in train_loader:
            x, c, y = x.to(device), c.to(device), y.to(device)

            optimizer.zero_grad()
            outputs = model(x, c)
            loss = criterion(outputs, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            bs = x.size(0)
            train_loss += loss.item() * bs
            gain, _, _ = _epoch_snr_gain(x, y, outputs)
            train_snr_gain += gain * bs
            n_train += bs

        train_loss /= n_train
        train_snr_gain /= n_train

        model.eval()
        test_loss = 0.0
        test_snr_gain = 0.0
        test_snr_in = 0.0
        test_snr_out = 0.0
        n_test = 0
        with torch.no_grad():
            for x, c, y in test_loader:
                x, c, y = x.to(device), c.to(device), y.to(device)
                outputs = model(x, c)
                loss = criterion(outputs, y)
                bs = x.size(0)
                test_loss += loss.item() * bs
                gain, s_in, s_out = _epoch_snr_gain(x, y, outputs)
                test_snr_gain += gain * bs
                test_snr_in += s_in * bs
                test_snr_out += s_out * bs
                n_test += bs

        test_loss /= n_test
        test_snr_gain /= n_test
        test_snr_in /= n_test
        test_snr_out /= n_test

        history["train_loss"].append(float(train_loss))
        history["test_loss"].append(float(test_loss))
        history["train_snr_gain"].append(float(train_snr_gain))
        history["test_snr_gain"].append(float(test_snr_gain))
        history["test_snr_in"].append(float(test_snr_in))
        history["test_snr_out"].append(float(test_snr_out))

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"Epoch {epoch+1}/{epochs} | "
                f"Train MSE {train_loss:.6f} | Test MSE {test_loss:.6f} | "
                f"SNR_in {test_snr_in:+.2f} dB -> SNR_out {test_snr_out:+.2f} dB "
                f"(gain {test_snr_gain:+.2f} dB)"
            )

    return model, history


def save_checkpoint(model, history, filename="lstm_filter.pth", seq_length=SEQ_LENGTH):
    torch.save({
        "model_state_dict": model.state_dict(),
        "history": history,
        "seq_length": seq_length,
    }, filename)
    print(f"Model saved to {filename}")
