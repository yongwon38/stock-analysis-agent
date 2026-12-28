import numpy as np
import torch

from src.tchin.gl import fd, fd_chin
from src.tchin.gl import run_recency as rr
from src.tchin.gl.run import label_masks
from src.tchin.ra import linear as ln


def test_half_life_and_hard_window():
    w = rr.day_weights(3000, {"half_life": 1250})(2000)
    assert w[1999] == 1 and np.isclose(w[749], 0.5)
    h = rr.day_weights(3000, {"last": 1250})(2000)
    assert h[:750].sum() == 0 and h[750:2000].all()
    assert np.isclose(rr.days_left(h[:2000]), 1250) and np.isclose(rr.days_left(np.ones(100)), 100)


def test_equal_weights_leave_r0_fits_unchanged_and_recent_rows_win():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(2000, 3))
    b = np.where(np.arange(2000)[:, None] < 1000, -1.0, 1.0)
    y = (z * b).sum(1)
    g = {"kind": "ridge", "alpha": 0.01}
    np.testing.assert_allclose(rr.weighted_linear(ln.fit_linear, 1e12, z, y, g), ln.fit_linear(z, y, g), atol=1e-8)
    assert rr.weighted_linear(ln.fit_linear, 200, z, y, g).min() > 0.8 > abs(ln.fit_linear(z, y, g)).max()


def test_trees_ignore_days_without_weight_and_the_search_year_keeps_equal_weights():
    rng = np.random.default_rng(1)
    n, k = 900, 20
    day = np.repeat(np.arange(n), k)
    x, member, masks = rng.normal(size=(n * k, 2)), np.ones(n * k, bool), label_masks(n, 800, 200, [1])
    z = np.where(day < 300, -1.0, 1.0) * x[:, 0]
    seen = []

    def weight(part):
        seen.append(part)
        return np.where(np.arange(n) >= 300, 1.0, 0.0)

    new = np.flatnonzero(day >= 800)
    p = dict(learning_rate=0.1, num_leaves=7, min_child_samples=20)
    f = fd.boosted(x, z, day, member, masks, 0, new, p, [20, 50], 0, 2, weight)[0]
    z2 = np.where(day < 300, 7.0, z)
    np.testing.assert_array_equal(f, fd.boosted(x, z2, day, member, masks, 0, new, p, [20, 50], 0, 2, weight)[0])
    assert set(seen) == {"fit", "refit"} and np.corrcoef(f, x[new, 0])[0, 1] > 0.9


def test_chance_size_of_a_block_is_the_same_with_equal_weights():
    rng = np.random.default_rng(2)
    n, k = 60, 5
    day = torch.arange(n).repeat_interleave(k)
    z, y = torch.tensor(rng.normal(size=(n * k, 3)), dtype=torch.float32), torch.tensor(rng.normal(size=n * k), dtype=torch.float32)
    g, om = torch.full((n * k,), 1 / (n * k)), torch.full((n,), 0.3, dtype=torch.float64)
    a, b = (fd_chin.noise(z, y, g, day, om, 4, weighted=q) for q in (False, True))
    np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-5)
