"""CHIN core with signed low-rank pairs and the whole RA-TCHIN mean model (RA-SPEC §4, §7)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from src.tchin.ra.axial import (
    AxialBlock,
    GroupTokenizer,
    SharedAxialEncoder,
    UntiedAxialEncoder,
    masked_pool,
)

GATES = ("static", "market", "context")


@dataclass(frozen=True)
class ModelConfig:
    p: int
    n_z: int
    n_market: int
    slots: int = 0
    n_out: int = 1                 # 1 = single horizon; 5 = multi-horizon sharing experiment
    r: int = 4
    rank: int = 2
    gate: str = "market"
    linear: bool = True            # False: staged fit, the linear branch is fixed outside
    chin: bool = True
    hidden: int = 4
    encoder: str = "none"          # none | T | V | TV
    d: int = 16
    heads: int = 1
    expansion: int = 1
    dropout: float = 0.1
    alpha: float = 0.2
    steps: int = 1                 # K
    tied: bool = True
    anchor: float = 0.0            # gamma
    patches: tuple[tuple[int, int], ...] = ((5, 24),)

    def __post_init__(self):
        if self.gate not in GATES or self.encoder not in ("none", "T", "V", "TV"):
            raise ValueError(f"unknown gate {self.gate!r} or encoder {self.encoder!r}")
        if self.gate == "context" and self.encoder == "none":
            raise ValueError("the contextual gate needs the axial encoder")


class RATchin(nn.Module):
    """Returns the linear branch l and the CHIN correction f, both in units of the target scale s_h.

    The encoder feeds the contextual gate only (RA-PAPER figure 1); mains and pairs stay explicit.
    """

    def __init__(self, cfg: ModelConfig, pairs: Tensor, triples: Tensor | None = None) -> None:
        super().__init__()
        self.cfg = c = cfg
        self.beta = nn.Parameter(torch.zeros(c.n_out, c.n_z)) if c.linear else None
        if not c.chin:
            return
        self.register_buffer("pairs", pairs.long())
        self.register_buffer("triples", triples.long() if triples is not None else None)
        e = len(pairs)
        self.b = nn.Parameter(torch.zeros(c.n_out))
        # a_j(u_j) = linear + lag x lag products + small tanh layer, per group
        self.main_lin = nn.Parameter(torch.zeros(c.n_out, c.p, c.r))
        self.main_quad = nn.Parameter(torch.zeros(c.n_out, c.p, c.r * (c.r + 1) // 2))
        self.main_w = nn.Parameter(torch.randn(c.p, c.r, c.hidden) * 0.3)
        self.main_c = nn.Parameter(torch.zeros(c.p, c.hidden))
        self.main_out = nn.Parameter(torch.zeros(c.n_out, c.p, c.hidden))
        self.v = nn.Parameter(torch.randn(c.p, c.r, c.rank) / c.r ** 0.5)
        self.w = nn.Parameter(torch.randn(c.n_out, e, c.rank) * 0.02)
        self.gate_b = nn.Parameter(torch.ones(c.n_out, e))
        n_ctx = {"static": 0, "market": c.n_market, "context": c.n_market + c.d}[c.gate]
        self.omega = nn.Parameter(torch.randn(c.n_out, e, n_ctx) * 0.02) if n_ctx else None
        if triples is not None:  # R4 only
            self.w3 = nn.Parameter(torch.randn(c.n_out, len(triples), c.rank) * 0.02)
        self.drop = nn.Dropout(c.dropout)
        self.tokenizer = self.encoder = None
        if c.encoder != "none":
            def block():
                return AxialBlock(c.d, c.heads, c.dropout, c.expansion, c.encoder, c.alpha)
            self.tokenizer = GroupTokenizer(c.slots, c.p, c.d, c.patches)
            self.encoder = (SharedAxialEncoder(block(), c.steps, c.anchor) if c.tied else
                            UntiedAxialEncoder([block() for _ in range(c.steps)], c.anchor))
            self.pool_norm = nn.LayerNorm(c.d)

    def context(self, market: Tensor, tokens: tuple[Tensor, ...] | None, valid: Tensor | None) -> Tensor | None:
        if self.omega is None:
            return None
        if self.cfg.gate == "market":
            return market
        pooled = self.pool_norm(masked_pool(self.encoder(self.tokenizer(tokens), valid), valid))
        return torch.cat([market, pooled], dim=-1)

    def terms(self, z: Tensor, u: Tensor, market: Tensor, tokens=None, valid=None) -> dict[str, Tensor]:
        """Every term of the ledger: linear [B,H,Z], b [H], main [B,H,p], pair [B,H,E], gate [B,H,E]."""
        out: dict[str, Tensor] = {}
        if self.beta is not None:
            out["linear"] = z.unsqueeze(1) * self.beta
        if not self.cfg.chin:
            return out
        hid = torch.tanh(torch.einsum("bjr,jrm->bjm", u, self.main_w) + self.main_c)
        hid = self.drop(hid - torch.tanh(self.main_c))  # a_j(0) = 0
        out["b"] = self.b
        i, k = torch.triu_indices(self.cfg.r, self.cfg.r, device=u.device)
        out["main"] = (torch.einsum("bjr,hjr->bhj", u, self.main_lin)
                       + torch.einsum("bjs,hjs->bhj", u[..., i] * u[..., k], self.main_quad)
                       + torch.einsum("bjm,hjm->bhj", hid, self.main_out))
        s = torch.einsum("bjr,jrq->bjq", u, self.v)
        prod = self.drop(s[:, self.pairs[:, 0]] * s[:, self.pairs[:, 1]])
        g = self.gate_b.unsqueeze(0)
        c = self.context(market, tokens, valid)
        if c is not None:
            g = g + torch.einsum("bc,hec->bhe", c, self.omega)
        out["gate"] = torch.tanh(g).expand(len(u), -1, -1)
        out["pair"] = out["gate"] * torch.einsum("beq,heq->bhe", prod, self.w)
        if self.triples is not None:
            t = self.triples
            out["triple"] = torch.einsum("beq,heq->bhe", s[:, t[:, 0]] * s[:, t[:, 1]] * s[:, t[:, 2]], self.w3)
        return out

    def forward(self, z: Tensor, u: Tensor, market: Tensor, tokens=None, valid=None) -> tuple[Tensor, Tensor]:
        t = self.terms(z, u, market, tokens, valid)
        zero = z.new_zeros(len(z), self.cfg.n_out)
        lin = t["linear"].sum(-1) if "linear" in t else zero
        f = zero
        if self.cfg.chin:
            f = t["b"] + t["main"].sum(-1) + t["pair"].sum(-1)
            if "triple" in t:
                f = f + t["triple"].sum(-1)
        return lin, f
