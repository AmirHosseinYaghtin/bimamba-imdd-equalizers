"""Simulated data for training and evaluation (data-centre scenario).

Training : TrainStream draws fresh crops every step on the GPU (torch backend); received power
           is uniform per crop and lane over cfg data.rop_train.
Validation / test : generated with the numpy backend from FIXED seeds, so every model and
           every baseline (scripts/sim_baselines.py) sees bit-identical data.
Model inputs follow the Phase 2 io modes (p2eq.data.io_rows): single, neighbors (radius r,
zeros beyond the edge lanes) and joint (all lanes in, all lanes out).
"""
import numpy as np

from ..data import io_rows
from .config import load_link_config
from .link import Link

VAL_SEED = 20261104
TEST_SEED = 777


def make_link(sim_cfg, backend="numpy", device="cpu"):
    """sim_cfg: the `data.sim` block of a training config, e.g. {preset: fr4_200g, set: {...}}."""
    sim_cfg = sim_cfg or {}
    return Link(load_link_config(sim_cfg.get("preset", "fr4_200g"), sim_cfg.get("set") or {}),
                backend=backend, device=device)


def items_for(mode, n_lanes, radius=1, channels=None):
    """(input rows, output rows) per model application: one per output lane for the shared
    modes, a single all-lanes item for joint."""
    if mode == "joint":
        return [io_rows("joint", 0, n_lanes)]
    chans = range(n_lanes) if channels is None else channels
    return [io_rows(mode, c, n_lanes, radius) for c in chans]


def gather_inputs(x, levels, items):
    """x [b, L, 2n], levels [b, L, n] (numpy or torch) -> inputs [b*items, C_in, 2n],
    targets [b*items, C_out, n]; row -1 = zeros."""
    is_np = isinstance(x, np.ndarray)
    if is_np:
        zx = np.zeros_like(x[:, :1])
        xp = np.concatenate([x, zx], 1)
    else:
        import torch
        xp = torch.cat([x, torch.zeros_like(x[:, :1])], 1)
    L = x.shape[1]
    xs, ys = [], []
    for i_rows, o_rows in items:
        idx = [r if r >= 0 else L for r in i_rows]
        xs.append(xp[:, idx])
        ys.append(levels[:, o_rows])
    if is_np:
        return np.concatenate(xs, 0), np.concatenate(ys, 0)
    import torch
    return torch.cat(xs, 0), torch.cat(ys, 0)


class TrainStream:
    """Fresh simulated crops per step. `next(step)` -> (x, y) tensors on the link's device."""

    def __init__(self, link, cfg, seed):
        self.link, self.seed = link, seed
        d, io = cfg["data"], cfg["io"]
        self.crop = cfg["crop"]["len"]
        self.rop = tuple(d["rop_train"])
        self.items = items_for(io["mode"], link.cfg.n_lanes, io.get("radius", 1), io.get("channels"))
        # crops per step so that a batch holds about `train.batch` model applications
        self.crops = max(1, int(round(cfg["train"]["batch"] / len(self.items))))

    def next(self, step):
        rng = np.random.default_rng([self.seed, 1, step])
        rop = rng.uniform(*self.rop, size=(self.crops, self.link.cfg.n_lanes))
        o = self.link.simulate(self.crop, rop, seed=[self.seed, 2, step], batch=self.crops, as_numpy=False)
        return gather_inputs(o["x"], o["levels"], self.items)


def fixed_crops(link, rops, n_crops, crop, seed=VAL_SEED):
    """Validation crops (numpy): for each received power, n_crops crops -> list of (rop, sim output)."""
    return [(r, link.simulate(crop, r, seed=[seed, i], batch=n_crops)) for i, r in enumerate(rops)]


def test_segment(link, rop, draw, n_symbols, edge, seed=TEST_SEED):
    """One long test segment per (received power, noise draw), identical for models and baselines.
    Returns x [L, 2(n + 2 edge)], levels [L, n + 2 edge] (numpy); score only [edge, edge + n)."""
    o = link.simulate(n_symbols + 2 * edge, rop, seed=[seed, int(round(10 * rop)) + 1000, draw])
    return o["x"][0], o["levels"][0]


def train_segment(link, rop, n_symbols, seed=TEST_SEED + 1):
    """Training data for the least-squares baselines at one received power."""
    o = link.simulate(n_symbols, rop, seed=[seed, int(round(10 * rop)) + 1000])
    return o["x"][0], o["levels"][0]
