import torch
from torch import nn
from .conv import Conv


class PooledBN(nn.BatchNorm2d):
    def forward(self, x):
        if self.training and x.size(0) == 1:
            return nn.functional.batch_norm(x, self.running_mean, self.running_var,
                                            self.weight, self.bias, False, 0.0, self.eps)
        return super().forward(x)


class DCA_CAFM(nn.Module):
    def __init__(self, channels, c):
        super().__init__()
        self.a = Conv(channels[0], c)
        self.b = Conv(channels[1], c)
        hidden = max(16, c // 4)
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), Conv(2*c, hidden), Conv(hidden, 2*c))
        self.gate[1].bn = PooledBN(hidden)
        self.gate[2].bn = PooledBN(2*c)
        self.project = Conv(c, c)

    def forward(self, inputs):
        a, b = self.a(inputs[0]), self.b(inputs[1])
        logits = self.gate(torch.cat((a, b), 1))
        w = logits.reshape(a.shape[0], 2, a.shape[1], 1, 1).softmax(1)
        return self.project(a * w[:, 0] + b * w[:, 1])
