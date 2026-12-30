from torch import nn


class Gate(nn.Module):
    def __init__(self, context, eta):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, context), nn.SiLU(), nn.Linear(context, 36))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.eta = eta

    def forward(self, x):
        # vol20, volume60, shock_vix in the validated FD ordering
        return 1 + self.eta * self.net(x[:, [4, 5, 29]]).tanh()
