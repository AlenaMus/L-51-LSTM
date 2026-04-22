import torch
import torch.nn as nn

class LSTMFilter(nn.Module):
    def __init__(self, hidden_dim=64, num_layers=1):
        super(LSTMFilter, self).__init__()
        
        # Input features: 1 (signal) + 4 (one-hot control vector) = 5
        self.input_dim = 5
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM Layer
        # batch_first=True means input shape is (Batch, Seq, Feature)
        self.lstm = nn.LSTM(self.input_dim, self.hidden_dim, self.num_layers, batch_first=True)
        
        # Fully connected output layer
        # Map hidden state to 1 output (the filtered signal value)
        self.fc = nn.Linear(self.hidden_dim, 1)
        
    def forward(self, x, c):
        """
        Args:
            x (Tensor): Signal window (Batch, Seq_Length, 1)
            c (Tensor): Control vector (Batch, 4)
        """
        batch_size, seq_len, _ = x.shape
        
        # Expand C to match sequence length: (Batch, Seq_Length, 4)
        c_expanded = c.unsqueeze(1).repeat(1, seq_len, 1)
        
        # Concatenate signal and control vector: (Batch, Seq_Length, 5)
        lstm_input = torch.cat((x, c_expanded), dim=2)
        
        # LSTM forward pass
        # out shape: (Batch, Seq_Length, Hidden_Dim)
        out, _ = self.lstm(lstm_input)
        
        # Map each time step's hidden state to a single output value
        # prediction shape: (Batch, Seq_Length, 1)
        prediction = self.fc(out)
        
        return prediction
