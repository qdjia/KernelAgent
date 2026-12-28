import torch


def stage(data, projection):
    features = data @ projection
    centered = features - features.mean(-1, True)
    return torch.sigmoid(centered) * centered
