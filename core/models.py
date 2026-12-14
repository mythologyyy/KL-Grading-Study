import torch
from torch import nn

class MultiModalFusionModel(nn.Module):

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.clinical = nn.Sequential(nn.Linear(39, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 128))
        self.gate = nn.Linear(128, 1024)
        self.classifier = nn.Sequential(nn.Linear(1152, 512), nn.ReLU(), nn.Linear(512, 5))

    def forward(self, x, c):
        h = self.clinical(c) if self.mode != 'image' else x.new_zeros((len(x), 128))
        if self.mode == 'numeric':
            x = torch.zeros_like(x)
        if self.mode == 'gate':
            x = x * torch.sigmoid(self.gate(h))
        return self.classifier(torch.cat([x, h], dim=1))
