from torch import nn


class LSTM(nn.Module):
    """One recurrent layer followed by the current action prediction."""

    def __init__(self, input_size, hidden_size=128, output_size=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
        )
        self.output = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, output_size),
        )
    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.output(sequence[:, -1])
