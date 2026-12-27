import torch
from torch import nn
from .conv import Conv


class DAD(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.direct = Conv(c1, c2, 3, 2)
        self.projected = nn.Sequential(nn.Conv2d(c1, c2, 1, bias=False), Conv(c2, c2, 3, 2))
        self.merge = Conv(2 * c2, c2, 1)

    def forward(self, x):
        return self.merge(torch.cat((self.direct(x), self.projected(x)), 1))
