import torch.nn as nn


class StaticMLP(nn.Module):
    """Diagnostic static-sign baseline; not an approved production architecture."""

    def __init__(self, input_dim=200, num_classes=44, dropout=0.30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x.view(x.size(0), -1))
