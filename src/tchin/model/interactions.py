"""Temporal CHIN core: main effects, low-rank lag-aware interactions, context corrections, additive ledger.

# REQ: SPEC-§2.2-01~04, PAPER-§3.2-01~04, SPEC-§2.3-01, SPEC-§2.3-05, SPEC-§2.3-06, SPEC-§3.1-01, SPEC-§9-02

    eta[d,h] = b[d,h] + sum_j sum_r beta[d,j,h,r] u[d,j,r]
             + sum_S sum_r (alpha[d,S,h,r] + sum_m gamma[d,S,h,r,m] g~_m(c^{-S})) prod_{j in S} u[d,j,r]

Location and scale have their own projections u (SPEC-§9-02 "μ/s 분리"); ``share_projection`` is the control of
SPEC-§3.1-05. ``terms`` returns every addend, with the context correction G apart from the base interaction, so
the ledger is the forward pass itself. Third-order atoms are a list chosen by discovery; the default is none.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import torch
from torch import Tensor, nn

from src.tchin.model.asset import AssetDeviation
from src.tchin.model.encoder import BasisProjection, VariableTCN
from src.tchin.model.heads import PooledCoefficient, StudentT, degrees_of_freedom, link_log_scale
from src.tchin.model.regime import RegimeGate
from src.tchin.model.temporal_basis import TemporalBasis

HEADS = ("mu", "s")
GATES = ("none", "signed", "scalar")
ENCODERS = ("basis", "tcn")


@dataclass(frozen=True)
class CoreConfig:
    rank: int = 8
    pairs: bool = True
    triples: tuple[tuple[int, int, int], ...] = ()
    gate: str = "none"          # signed: per-rank mixture; scalar: one factor per atom (control, SPEC-§2.3-04)
    n_states: int = 4
    pooling: str = "partial"
    tau: float = 1.0
    encoder: str = "basis"
    share_projection: bool = False
    scale_link: str = "exp"
    asset_dim: int = 0          # panel: size of e_a (SPEC-§7-01); 0 = no asset term

    def __post_init__(self):
        if self.gate not in GATES or self.encoder not in ENCODERS:
            raise ValueError(f"unknown gate {self.gate!r} or encoder {self.encoder!r}")
        if self.gate != "none" and not self.pairs:
            raise ValueError("the gate acts on interactions; it needs pairs")


@dataclass
class Terms:
    """Addends of eta per head: bias [H], main [B,p,H], inter/context {order: [B,n_atoms,H]}, asset [B,1+p,H]."""

    bias: Tensor
    main: Tensor
    inter: dict[int, Tensor] = field(default_factory=dict)
    context: dict[int, Tensor] = field(default_factory=dict)
    asset: Tensor | None = None

    def total(self) -> Tensor:
        out = self.bias + self.main.sum(1)
        for part in (*self.inter.values(), *self.context.values()):
            out = out + part.sum(1)
        return out if self.asset is None else out + self.asset.sum(1)


class _Order(nn.Module):
    """All atoms of one interaction order for one head."""

    def __init__(self, atoms: list[tuple[int, ...]], n_h: int, cfg: CoreConfig, device):
        super().__init__()
        self.register_buffer("atoms", torch.tensor(atoms, device=device), persistent=False)
        kw = {"pooling": cfg.pooling, "tau": cfg.tau, "device": device}
        self.alpha = PooledCoefficient(len(atoms), n_h, cfg.rank, **kw)
        self.gate = cfg.gate
        shape = {"signed": (cfg.rank, cfg.n_states), "scalar": (cfg.n_states,)}.get(cfg.gate)
        self.gamma = PooledCoefficient(len(atoms), n_h, *shape, **kw) if shape else None

    def forward(self, u: Tensor, g: Tensor | None) -> tuple[Tensor, Tensor | None]:
        prod = u[:, self.atoms].prod(dim=2)  # [B, A, R]
        base = torch.einsum("bar,ahr->bah", prod, self.alpha())
        if self.gamma is None:
            return base, None
        if self.gate == "signed":
            return base, torch.einsum("bar,ahrm,bam->bah", prod, self.gamma(), g)
        return base, base * torch.einsum("ahm,bam->bah", self.gamma(), g)


class TCHIN(nn.Module):
    """Input: z [B, C, q]; the TCN control also takes day-basis windows v [B, L, C]."""

    def __init__(self, basis: TemporalBasis, n_horizons: int, cfg: CoreConfig, n_assets: int = 0, n_sectors: int = 0):
        super().__init__()
        self.cfg, self.n_horizons = cfg, n_horizons
        cg, p, dev = basis.column_group, basis.layout.p, basis.column_group.device
        atoms = {2: list(combinations(range(p), 2)) if cfg.pairs else [], 3: [tuple(t) for t in cfg.triples]}
        self.orders = [o for o, a in atoms.items() if a]

        def encoder():
            if cfg.encoder == "tcn":
                return VariableTCN(cg, p, cfg.rank).to(dev)
            return BasisProjection(cg, p, basis.q, cfg.rank)

        self.encoders = nn.ModuleDict({"mu": encoder()} if cfg.share_projection else {d: encoder() for d in HEADS})
        self.bias = nn.ParameterDict({d: nn.Parameter(torch.zeros(n_horizons, device=dev)) for d in HEADS})
        self.beta = nn.ModuleDict({d: PooledCoefficient(p, n_horizons, cfg.rank, pooling=cfg.pooling, tau=cfg.tau,
                                                        device=dev) for d in HEADS})
        self.inter = nn.ModuleDict({f"{d}{o}": _Order(atoms[o], n_horizons, cfg, dev)
                                    for d in HEADS for o in self.orders})
        self.gates = nn.ModuleDict({str(o): RegimeGate(basis.layout, cg, basis.q, cfg.n_states, atoms[o])
                                    for o in self.orders} if cfg.gate != "none" else {})
        self.raw_df = nn.Parameter(torch.full((n_horizons,), 3.0, device=dev))  # nu starts near 5
        self.asset = AssetDeviation(n_assets, n_sectors, cfg.asset_dim, HEADS, p, n_horizons, cfg.rank,
                                    dev) if cfg.asset_dim else None

    def _u(self, head: str, x: Tensor, x_ref: Tensor | None) -> Tensor:
        enc = self.encoders["mu" if self.cfg.share_projection else head]
        if self.cfg.encoder == "basis":
            return enc(x)  # z is already centered on the path reference, so u is too
        return enc(x) - enc(x_ref).mean(0, keepdim=True)

    def terms(self, z: Tensor, z_ref: Tensor, v: Tensor | None = None, v_ref: Tensor | None = None,
              asset: tuple[Tensor, Tensor] | None = None) -> dict[str, Terms]:
        """``asset`` = (asset index, sector index) of each row; needed iff the model has an asset term."""
        x, x_ref = (z, None) if self.cfg.encoder == "basis" else (v, v_ref)
        gates = {o: self.gates[str(o)](z, z_ref) if len(self.gates) else None for o in self.orders}
        out = {}
        for d in HEADS:
            u = self._u(d, x, x_ref)
            t = Terms(self.bias[d], torch.einsum("bjr,jhr->bjh", u, self.beta[d]()))
            for o in self.orders:
                t.inter[o], ctx = self.inter[f"{d}{o}"](u, gates[o])
                if ctx is not None:
                    t.context[o] = ctx
            if self.asset is not None:
                t.asset = self.asset(d, u, *asset)
            out[d] = t
        return out

    def forward(self, z: Tensor, z_ref: Tensor, v: Tensor | None = None, v_ref: Tensor | None = None,
                asset: tuple[Tensor, Tensor] | None = None) -> StudentT:
        t = self.terms(z, z_ref, v, v_ref, asset)
        return StudentT(t["mu"].total(), link_log_scale(t["s"].total(), self.cfg.scale_link),
                        degrees_of_freedom(self.raw_df))
