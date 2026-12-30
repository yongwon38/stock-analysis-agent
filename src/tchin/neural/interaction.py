import torch


def aggregate(p):
    """Sum products of distinct own features and all own × shock products."""
    own = p[:, :24].float()
    total = own.sum(1)
    intra = (total.square() - own.square().sum(1)) * 0.5
    cross = total * p[:, 24:].float().sum(1)
    return torch.cat((intra, cross), 1)
