import torch


def daily(error, day):
    dates, idx, count = torch.unique(day, return_inverse=True, return_counts=True)
    mse = error.new_zeros(len(dates)).index_add_(0, idx, error.square()) / count
    return dates, mse


def objective(error, day, reference, half_life, normalizer):
    dates, mse = daily(error, day)
    weight = torch.exp2((dates - reference) / half_life)
    return (mse * weight).sum() / normalizer
