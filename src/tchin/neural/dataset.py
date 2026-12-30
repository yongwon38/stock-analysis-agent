"""Aligned FD rows. Scale using only eligible, mature training rows."""

import numpy as np
import torch

from src.tchin.gl.run import label_masks
from src.tchin.gl.sense import scaled


def split(u, start, end, h, y):
    masks = label_masks(len(u.d.dates), start, u.base["window"]["search"], [h])
    eligible = u.member & ~u.samsung & np.isfinite(y)
    out = {key: np.flatnonzero(eligible & mask[u.day, 0]) for key, mask in masks.items()}
    out["test"] = np.flatnonzero((u.member | u.samsung) & (u.day >= start) & (u.day < end))
    if any(not len(v) for v in out.values()):
        raise ValueError("Empty panel partition")
    return out


def sequences(x, stock, day, rows, length):
    lag = torch.arange(length - 1, -1, -1, device=x.device)
    idx = rows[:, None] - lag
    safe = idx.clamp_min(0)
    valid = (idx >= 0) & (stock[safe] == stock[rows, None]) & (day[safe] == day[rows, None] - lag)
    return x[safe].masked_fill(~valid[:, :, None], 0.0), valid


def batches(day, rows, size, rng=None):
    """Pack complete trading days. Never split the cross section."""
    ordered = rows[np.argsort(day[rows], kind="stable")]
    groups = np.split(ordered, np.flatnonzero(np.diff(day[ordered])) + 1)
    if rng is not None:
        rng.shuffle(groups)
    buf, n = [], 0
    for group in groups:
        if buf and n + len(group) > size:
            yield np.concatenate(buf)
            buf, n = [], 0
        buf.append(group)
        n += len(group)
    if buf:
        yield np.concatenate(buf)


class Panel:
    def __init__(self, x, y, stock, day, device):
        self.day = day
        self.x = torch.as_tensor(x, dtype=torch.float32, device=device)
        self.y = torch.as_tensor(y, dtype=torch.float32, device=device)
        self.stock = torch.as_tensor(stock, device=device)
        self.days = torch.as_tensor(day, dtype=torch.long, device=device)

    def scale(self, rows):
        fit = torch.zeros(len(self.x), dtype=torch.bool, device=self.x.device)
        fit[torch.as_tensor(rows, device=self.x.device)] = True
        self.z = scaled(self.x, fit)
