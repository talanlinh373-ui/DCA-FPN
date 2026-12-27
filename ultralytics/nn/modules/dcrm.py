from torch import nn
from .conv import Conv


class DCRM(nn.Module):
    def __init__(self, c1, c, k=7):
        super().__init__()
        if k < 1 or k % 2 == 0:
            raise ValueError("An odd, positive kernel size is required")
        self.align = Conv(c1, c)
        self.local = Conv(c, c, 3, g=c)
        self.context = Conv(c, c, k, g=c)
        self.long_range = nn.Sequential(Conv(c, c, (1, k), g=c), Conv(c, c, (k, 1), g=c))
        h = max(16, c // 8)
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, h, 1),
                                  nn.SiLU(), nn.Conv2d(h, 3*c, 1))
        self.out = Conv(c, c, 1, act=False)
        self.act = nn.SiLU()

    def forward(self, x):
        z = self.align(x)
        w = self.gate(z).reshape(z.shape[0], 3, z.shape[1], 1, 1).softmax(1)
        routed = self.local(z)*w[:, 0] + self.context(z)*w[:, 1] + self.long_range(z)*w[:, 2]
        return self.act(self.out(routed) + z)
