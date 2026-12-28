import torch
import torch.nn.functional as F


class Projection(torch.nn.Module):
    def forward(self, x, left, right, down):
        gate = F.linear(x, left)
        up = F.linear(x, right)
        mixed = F.silu(gate) * up
        projected = F.linear(mixed, down)
        return projected + x * torch.sigmoid(x)
