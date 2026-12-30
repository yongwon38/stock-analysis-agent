"""Only explicitly requested runs call these routines."""

import time

import numpy as np
import torch

from .config import TEMPORAL
from .dataset import batches, sequences
from .loss import daily, objective
from .model import Predictor


def forward(net, p, ix, c):
    device = p.x.device
    length = c["lookback"] if net.name in TEMPORAL else 1
    x, valid = sequences(p.z, p.stock, p.days, ix, length)
    mixed = c["bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
        out, reg = net(x, valid)
    return out.float(), reg


@torch.no_grad()
def predict(net, p, rows, c):
    net.eval()
    out = []
    for part in np.array_split(rows, max(1, int(np.ceil(len(rows) / c["batch_size"])))):
        ix = torch.as_tensor(part, device=p.x.device)
        out.append(forward(net, p, ix, c)[0])
    return torch.cat(out)


def fit(name, p, parts, c, checkpoint):
    """Select duration on validation, restart from seed and refit. Resume at epoch boundaries."""
    device = p.x.device
    state = (
        torch.load(checkpoint, map_location=device, weights_only=True)
        if checkpoint.exists()
        else {}
    )
    best_epoch = state.get("best_epoch", 0)
    best = state.get("best", float("inf"))
    for phase in ("fit", "refit"):
        if phase == "fit" and state.get("phase") == "refit":
            continue
        rows = parts[phase]
        p.scale(rows)
        torch.manual_seed(c["seed"])
        net = Predictor(name, c).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
        start = 0
        if state.get("phase") == phase:
            net.load_state_dict(state["net"])
            optimizer.load_state_dict(state["optimizer"])
            start = state["epoch"]
        valid = torch.as_tensor(parts["search"], device=device)
        ref = int(p.day[rows].max())
        dates = np.unique(p.day[rows]).astype(float)
        total = float(np.exp2((dates - ref) / c["half_life"]).sum())
        for epoch in range(start + 1, 1 + (c["epochs"] if phase == "fit" else best_epoch)):
            if phase == "fit" and epoch - 1 - best_epoch >= c["patience"]:
                break
            net.train()
            rng = np.random.default_rng(c["seed"] + epoch)
            groups = list(batches(p.day, rows, c["batch_size"], rng))
            # Average of batch objectives equals the full date-weighted objective.
            normalizer = total / len(groups)
            for batch in groups:
                ix = torch.as_tensor(batch, device=device)
                optimizer.zero_grad(set_to_none=True)
                pred, reg = forward(net, p, ix, c)
                loss = objective(pred - p.y[ix], p.days[ix], ref, c["half_life"], normalizer) + reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            if phase == "fit":
                val = predict(net, p, parts["search"], c)
                score = daily(val - p.y[valid], p.days[valid])[1].mean().item()
                if not np.isfinite(score):
                    raise FloatingPointError("Nonfinite validation loss")
                if score < best:
                    best, best_epoch = score, epoch
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(
                dict(
                    phase=phase,
                    epoch=epoch,
                    best=best,
                    best_epoch=best_epoch,
                    net=net.state_dict(),
                    optimizer=optimizer.state_dict(),
                ),
                tmp,
            )
            # Windows sync clients can briefly hold the previous checkpoint open.
            for attempt in range(8):
                try:
                    tmp.replace(checkpoint)
                    break
                except PermissionError:
                    if attempt == 7:
                        raise
                    time.sleep(0.05 * 2**attempt)
    pred = predict(net, p, parts["test"], c).cpu().numpy()
    if not np.isfinite(pred).all():
        raise FloatingPointError("Nonfinite forecast")
    return pred, dict(best_epoch=best_epoch, validation_mse=best)


def mse_control(s, k, h, y):
    """M3 A grid with day-mean MSE: omega=1 removes the GLS correction."""
    from src.tchin.gl import run_derived as rd
    from src.tchin.gl.run_fd_gl import Fitted

    problem = rd.Problem(s.u, k, h, y, s.dev)
    for key, part in problem.part.items():
        part.om = torch.ones_like(part.om)
        problem.split[key] = (1.0, 0.0)
    model = Fitted(problem, s.L)
    q = model.search("M2")
    return model.forecast("M2", q["best"], q["zero"])
