import torch
import numpy as np
from src.model import LSTMFilter

def load_model(filename):
    """Loads a trained LSTM model checkpoint (weights_only=False — we own these files)."""
    checkpoint = torch.load(filename, weights_only=False)
    model = LSTMFilter()
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint['history'], checkpoint['seq_length']

def predict_signal(model, noisy_signal, target_id, seq_length):
    """
    Performs inference on a signal segment.
    Args:
        model: Trained LSTMFilter.
        noisy_signal: Input noisy vector (N samples).
        target_id: Indicator for the frequency to filter.
        seq_length: Sequence length (L).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Reshape input for sequence windows of size L
    # If the input is N samples, we need to handle the windows
    num_samples = len(noisy_signal)
    
    # We'll use a sliding window with no overlap for simplicity in reconstruction
    # Padding if necessary
    pad_len = (seq_length - (num_samples % seq_length)) % seq_length
    noisy_padded = np.pad(noisy_signal, (0, pad_len), 'constant')
    
    # Reshape into windows: (Num_Windows, L, 1)
    windows = noisy_padded.reshape(-1, seq_length, 1)
    windows_tensor = torch.tensor(windows, dtype=torch.float32).to(device)
    
    # Control Vector C (4-bit)
    # CONFIGS ids are [1, 2, 3, 4]
    c_vector = np.zeros(4, dtype=np.float32)
    c_vector[target_id - 1] = 1.0 # ID 1 is index 0
    c_tensor = torch.tensor(c_vector, dtype=torch.float32).unsqueeze(0).repeat(windows.shape[0], 1).to(device)
    
    with torch.no_grad():
        # prediction shape: (Num_Windows, L, 1)
        prediction = model(windows_tensor, c_tensor)
        
    # Reconstruct signal
    predicted_signal = prediction.cpu().numpy().flatten()
    
    # Remove padding if it was added
    if pad_len > 0:
        predicted_signal = predicted_signal[:-pad_len]
        
    return predicted_signal
