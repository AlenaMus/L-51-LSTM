import argparse
from src.dataset import prepare_data_loaders
from src.train import train_model, save_checkpoint
from src.constants import SEQ_LENGTH


def run_training(seq_length=SEQ_LENGTH, epochs=50, filename=None, num_items=10000, batch_size=64):
    print(f"--- Initializing Training Pipeline (L={seq_length}) ---")
    print("Per-sample randomization: amplitude ~ U(0.5, 1.5), phase ~ U(0, 2pi), noise_std ~ U(0.05, 0.4)")

    train_loader, test_loader = prepare_data_loaders(
        seq_length=seq_length,
        batch_size=batch_size,
        num_total=num_items,
    )

    model, history = train_model(train_loader, test_loader, epochs=epochs)

    if filename is None:
        filename = f"lstm_filter_L{seq_length}.pth"
    save_checkpoint(model, history, filename, seq_length=seq_length)
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LSTM Bandpass Filter")
    parser.add_argument("--L", type=int, default=SEQ_LENGTH, help="Sequence Length (L)")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--items", type=int, default=10000, help="Total samples per epoch")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")

    args = parser.parse_args()
    run_training(
        seq_length=args.L,
        epochs=args.epochs,
        num_items=args.items,
        batch_size=args.batch_size,
    )
