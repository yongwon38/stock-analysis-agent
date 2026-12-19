from __future__ import annotations

import json
import math
import os
import random
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg
try:
    import matplotlib.pyplot as plt
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "This experiment requires matplotlib and PyTorch. "
        "Install CPU PyTorch with: uv pip install torch --index-url https://download.pytorch.org/whl/cpu"
    ) from exc
from dotenv import load_dotenv
from torch.distributions import StudentT
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "agbm_samsung_outputs"
NOTEBOOK_PATH = ROOT / "agbm_samsung_experiment.ipynb"
REPORT_PATH = ROOT / "agbm_samsung_report.md"
NIGHT_FUTURES_PRICE_COLUMNS = {
    "futures_kospi200_night_open",
    "futures_kospi200_night_high",
    "futures_kospi200_night_low",
    "futures_kospi200_night_close",
}


@dataclass(frozen=True)
class ExperimentConfig:
    target_col: str = "kr_005930_close"
    seq_len: int = 60
    horizon: int = 1
    valid_ratio: float = 0.15
    test_ratio: float = 0.15
    missing_threshold: float = 0.50
    minimum_night_futures_rows: int = 120
    batch_size: int = 64
    epochs: int = 8
    learning_rate: float = 1e-3
    latent_dim: int = 16
    attention_dim: int = 16
    attention_heads: int = 2
    cov_rank: int = 4
    dropout: float = 0.10
    kl_beta: float = 1e-4
    mc_samples_train: int = 1
    mc_samples_eval: int = 4
    predictive_draws: int = 128
    seed: int = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_wide_data() -> pd.DataFrame:
    load_dotenv(ROOT.parent / ".env", encoding="utf-8-sig")
    load_dotenv(ROOT.parent / ".env.local", encoding="utf-8-sig", override=False)
    database_url = os.getenv("SUPABASE_DB_URL") or os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("SUPABASE_DB_URL or DATABASE_URL is required.")

    with psycopg.connect(database_url, prepare_threshold=None) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM market_data_daily_wide ORDER BY trade_date")
            columns = [desc.name for desc in cur.description]
            rows = cur.fetchall()
    df = pd.DataFrame(rows, columns=columns)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


def transform_wide_features(df: pd.DataFrame, cfg: ExperimentConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    original_df = df
    night_futures_enabled = False
    if NIGHT_FUTURES_PRICE_COLUMNS.issubset(df.columns):
        night_complete = df[list(NIGHT_FUTURES_PRICE_COLUMNS)].notna().all(axis=1)
        if int(night_complete.sum()) >= cfg.minimum_night_futures_rows:
            first_night_index = night_complete[night_complete].index[0]
            first_night_date = df.loc[first_night_index, "trade_date"]
            df = df.loc[df["trade_date"] >= first_night_date].copy()
            night_futures_enabled = True

    excluded = {"trade_date", "created_at", "updated_at"}
    data_cols = [col for col in df.columns if col not in excluded]
    missing_rate = df[data_cols].isna().mean().sort_values(ascending=False)
    kept_raw_cols = missing_rate[missing_rate <= cfg.missing_threshold].index.tolist()
    dropped_raw_cols = missing_rate[missing_rate > cfg.missing_threshold].index.tolist()
    if cfg.target_col not in kept_raw_cols:
        raise RuntimeError(f"Target column was dropped by missing filter: {cfg.target_col}")

    raw = df[["trade_date", *kept_raw_cols]].copy()
    raw[kept_raw_cols] = raw[kept_raw_cols].astype(float)
    raw[kept_raw_cols] = raw[kept_raw_cols].ffill()

    out = pd.DataFrame({"trade_date": raw["trade_date"]})
    for col in kept_raw_cols:
        series = raw[col]
        if col in NIGHT_FUTURES_PRICE_COLUMNS:
            continue
        if col.endswith("_volume"):
            out[f"{col}_log1p"] = np.log1p(series.clip(lower=0))
            out[f"{col}_chg"] = out[f"{col}_log1p"].diff()
        elif col.endswith("_close") or col.startswith(("index_", "fx_", "commodity_", "rate_", "risk_")):
            positive = series.where(series > 0)
            out[f"{col}_ret"] = np.log(positive).diff()
        else:
            out[f"{col}_diff"] = series.diff()

    if night_futures_enabled and NIGHT_FUTURES_PRICE_COLUMNS.issubset(raw.columns):
        night_open = raw["futures_kospi200_night_open"].where(
            raw["futures_kospi200_night_open"] > 0
        )
        night_high = raw["futures_kospi200_night_high"].where(
            raw["futures_kospi200_night_high"] > 0
        )
        night_low = raw["futures_kospi200_night_low"].where(
            raw["futures_kospi200_night_low"] > 0
        )
        night_close = raw["futures_kospi200_night_close"].where(
            raw["futures_kospi200_night_close"] > 0
        )
        out["futures_kospi200_night_return"] = np.log(night_close / night_open)
        out["futures_kospi200_night_range"] = np.log(night_high / night_low)
        if "index_kospi200_close" in raw.columns:
            previous_spot = raw["index_kospi200_close"].where(
                raw["index_kospi200_close"] > 0
            ).shift(1)
            out["futures_kospi200_night_basis"] = night_close - previous_spot

    target_price = raw[cfg.target_col].where(raw[cfg.target_col] > 0)
    out["target"] = np.log(target_price).diff().shift(-cfg.horizon)
    out["target_date"] = out["trade_date"].shift(-cfg.horizon)
    feature_cols = [c for c in out.columns if c not in {"trade_date", "target", "target_date"}]

    # Keep rows with valid target. Feature NaNs are handled after temporal split using train medians.
    out = out.dropna(subset=["target", "target_date"]).reset_index(drop=True)
    metadata = {
        "raw_rows": len(original_df),
        "effective_rows": len(df),
        "raw_data_columns": len(data_cols),
        "kept_raw_columns": kept_raw_cols,
        "dropped_raw_columns": dropped_raw_cols,
        "feature_columns": feature_cols,
        "missing_rate": missing_rate.to_dict(),
        "date_min": str(original_df["trade_date"].min().date()),
        "date_max": str(df["trade_date"].max().date()),
        "effective_date_min": str(df["trade_date"].min().date()),
        "night_futures_enabled": night_futures_enabled,
    }
    return out, metadata


def chronological_split_indices(n: int, valid_ratio: float, test_ratio: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    test_n = int(n * test_ratio)
    valid_n = int(n * valid_ratio)
    train_n = n - valid_n - test_n
    if train_n <= 0 or valid_n <= 0 or test_n <= 0:
        raise RuntimeError("Not enough samples for chronological split.")
    return (
        np.arange(0, train_n),
        np.arange(train_n, train_n + valid_n),
        np.arange(train_n + valid_n, n),
    )


def make_windows(data: pd.DataFrame, feature_cols: list[str], cfg: ExperimentConfig) -> dict[str, Any]:
    values = data[feature_cols].to_numpy(dtype=np.float64)
    target = data["target"].to_numpy(dtype=np.float64)
    dates = data["target_date"].to_numpy()

    # Build raw windows first; train-only imputation/scaling happens below.
    xs: list[np.ndarray] = []
    ys: list[float] = []
    meta_dates: list[Any] = []
    for end_idx in range(cfg.seq_len - 1, len(data) - cfg.horizon):
        xs.append(values[end_idx - cfg.seq_len + 1 : end_idx + 1])
        ys.append(target[end_idx])
        meta_dates.append(dates[end_idx])
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64).reshape(-1, 1)
    train_idx, valid_idx, test_idx = chronological_split_indices(len(x), cfg.valid_ratio, cfg.test_ratio)

    train_flat = x[train_idx].reshape(-1, x.shape[-1])
    med = np.nanmedian(train_flat, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    x = np.where(np.isnan(x), med.reshape(1, 1, -1), x)

    mean = x[train_idx].reshape(-1, x.shape[-1]).mean(axis=0)
    std = x[train_idx].reshape(-1, x.shape[-1]).std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    x = (x - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)

    y_mean = y[train_idx].mean(axis=0)
    y_std = y[train_idx].std(axis=0)
    y_std = np.where(y_std < 1e-12, 1.0, y_std)

    meta = pd.DataFrame({"target_date": pd.to_datetime(meta_dates)})
    return {
        "X_train": x[train_idx].astype(np.float32),
        "y_train": y[train_idx].astype(np.float32),
        "X_valid": x[valid_idx].astype(np.float32),
        "y_valid": y[valid_idx].astype(np.float32),
        "X_test": x[test_idx].astype(np.float32),
        "y_test": y[test_idx].astype(np.float32),
        "meta_train": meta.iloc[train_idx].reset_index(drop=True),
        "meta_valid": meta.iloc[valid_idx].reset_index(drop=True),
        "meta_test": meta.iloc[test_idx].reset_index(drop=True),
        "feature_median": med,
        "feature_mean": mean,
        "feature_std": std,
        "target_mean": y_mean,
        "target_std": y_std,
    }


def safe_cholesky(sigma: torch.Tensor, jitter: float = 1e-5) -> torch.Tensor:
    eye = torch.eye(sigma.size(-1), device=sigma.device, dtype=sigma.dtype)
    for i in range(5):
        try:
            return torch.linalg.cholesky(sigma + (10**i) * jitter * eye)
        except RuntimeError:
            continue
    return torch.linalg.cholesky(sigma + 1e-1 * eye)


def matrix_normal_kl(mean: torch.Tensor, sigma_q: torch.Tensor, sigma_p: torch.Tensor) -> torch.Tensor:
    # mean: [B, D, F], covariance: [B, F, F], row covariance is I_D.
    _, latent_dim, num_features = mean.shape
    chol_p = safe_cholesky(sigma_p)
    inv_p_sigma_q = torch.cholesky_solve(sigma_q, chol_p)
    trace_term = inv_p_sigma_q.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    logdet_q = 2.0 * torch.log(torch.diagonal(safe_cholesky(sigma_q), dim1=-2, dim2=-1)).sum(dim=-1)
    logdet_p = 2.0 * torch.log(torch.diagonal(chol_p, dim1=-2, dim2=-1)).sum(dim=-1)
    mean_t = mean.transpose(1, 2)
    inv_p_mean_t = torch.cholesky_solve(mean_t, chol_p)
    mean_term = (mean_t * inv_p_mean_t).sum(dim=(1, 2))
    return 0.5 * (latent_dim * (trace_term - logdet_q + logdet_p - num_features) + mean_term)


class AGBMConfig:
    def __init__(self, input_dim: int, cfg: ExperimentConfig) -> None:
        self.input_dim = input_dim
        self.latent_dim = cfg.latent_dim
        self.attention_dim = cfg.attention_dim
        self.attention_heads = cfg.attention_heads
        self.cov_rank = cfg.cov_rank
        self.dropout = cfg.dropout
        self.kl_beta = cfg.kl_beta


class AttentionGuidedBayesianProjection(nn.Module):
    def __init__(self, config: AGBMConfig) -> None:
        super().__init__()
        self.config = config
        self.summary_proj = nn.Sequential(
            nn.Linear(5, config.attention_dim),
            nn.GELU(),
            nn.Linear(config.attention_dim, config.attention_dim),
        )
        self.feature_attn = nn.MultiheadAttention(
            config.attention_dim,
            config.attention_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(config.attention_dim)
        self.mean_head = nn.Linear(config.attention_dim, config.latent_dim)
        self.q_factor = nn.Linear(config.attention_dim, config.cov_rank)
        self.q_diag = nn.Linear(config.attention_dim, 1)
        self.p_factor = nn.Linear(config.attention_dim, config.cov_rank)
        self.p_diag = nn.Linear(config.attention_dim, 1)

    def _summary(self, x: torch.Tensor) -> torch.Tensor:
        stats = torch.stack(
            [x.mean(1), x.std(1, unbiased=False), x[:, -1, :], x.amin(1), x.amax(1)],
            dim=-1,
        )
        return self.summary_proj(stats)

    @staticmethod
    def _cov(factor: torch.Tensor, diag_raw: torch.Tensor) -> torch.Tensor:
        diag = F.softplus(diag_raw.squeeze(-1)) + 1e-4
        eye = torch.eye(factor.size(1), device=factor.device, dtype=factor.dtype).unsqueeze(0)
        return factor @ factor.transpose(-1, -2) + torch.diag_embed(diag) + 1e-4 * eye

    def forward(self, x: torch.Tensor, mc_samples: int) -> dict[str, torch.Tensor]:
        tokens = self._summary(x)
        attn_out, attn = self.feature_attn(tokens, tokens, tokens, need_weights=True)
        tokens = self.norm(tokens + attn_out)
        mean = self.mean_head(tokens).transpose(1, 2)
        sigma_q = self._cov(self.q_factor(tokens), self.q_diag(tokens))
        sigma_p = self._cov(self.p_factor(tokens), self.p_diag(tokens))
        chol_q = safe_cholesky(sigma_q)
        eps = torch.randn(
            mc_samples,
            x.size(0),
            self.config.latent_dim,
            self.config.input_dim,
            device=x.device,
            dtype=x.dtype,
        )
        noise = torch.einsum("sbdf,bfg->sbdg", eps, chol_q.transpose(-1, -2))
        weights = mean.unsqueeze(0) + noise
        z = torch.einsum("btf,sbdf->sbtd", x, weights)
        return {
            "z": z,
            "kl": matrix_normal_kl(mean, sigma_q, sigma_p),
            "interaction": 0.5 * (attn + attn.transpose(-1, -2)),
        }


class AGBMStudentT(nn.Module):
    def __init__(self, config: AGBMConfig) -> None:
        super().__init__()
        self.config = config
        self.projection = AttentionGuidedBayesianProjection(config)
        self.encoder = nn.GRU(config.latent_dim, config.latent_dim, batch_first=True)
        self.encoder_proj = nn.Linear(config.latent_dim, config.latent_dim)
        self.norm = nn.LayerNorm(config.latent_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.mu = nn.Linear(config.latent_dim, 1)
        self.scale = nn.Linear(config.latent_dim, 1)
        self.df = nn.Linear(config.latent_dim, 1)

    def forward(self, x: torch.Tensor, mc_samples: int) -> dict[str, torch.Tensor]:
        proj = self.projection(x, mc_samples)
        z = proj["z"]
        s, b, t, d = z.shape
        z_flat = z.reshape(s * b, t, d)
        enc, _ = self.encoder(z_flat)
        h = self.norm(self.encoder_proj(enc[:, -1, :]))
        h = self.dropout(h)
        return {
            "mu": self.mu(h),
            "scale": F.softplus(self.scale(h)) + 1e-5,
            "df": F.softplus(self.df(h)) + 2.0,
            "kl": proj["kl"],
            "interaction": proj["interaction"],
            "mc_samples": torch.tensor(s),
            "batch_size": torch.tensor(b),
        }

    def loss(self, x: torch.Tensor, y: torch.Tensor, mc_samples: int) -> dict[str, torch.Tensor]:
        out = self.forward(x, mc_samples)
        s = int(out["mc_samples"])
        b = int(out["batch_size"])
        y_mc = y.unsqueeze(0).expand(s, -1, -1).reshape(s * b, 1)
        log_prob = StudentT(df=out["df"], loc=out["mu"], scale=out["scale"]).log_prob(y_mc).sum(-1)
        nll = -log_prob.mean()
        kl = out["kl"].mean()
        loss = nll + self.config.kl_beta * kl
        return {"loss": loss, "nll": nll, "kl": kl}


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def train_model(splits: dict[str, Any], cfg: ExperimentConfig, input_dim: int) -> tuple[AGBMStudentT, list[dict[str, float]]]:
    device = torch.device("cpu")
    model = AGBMStudentT(AGBMConfig(input_dim, cfg)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=1e-4)
    train_loader = make_loader(splits["X_train"], splits["y_train"], cfg.batch_size, True)
    valid_loader = make_loader(splits["X_valid"], splits["y_valid"], cfg.batch_size * 2, False)
    history: list[dict[str, float]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_valid = math.inf

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        totals = {"loss": 0.0, "nll": 0.0, "kl": 0.0, "n": 0}
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = model.loss(x.to(device), y.to(device), cfg.mc_samples_train)
            out["loss"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            n = x.size(0)
            totals["loss"] += float(out["loss"].detach()) * n
            totals["nll"] += float(out["nll"].detach()) * n
            totals["kl"] += float(out["kl"].detach()) * n
            totals["n"] += n

        valid = evaluate_loss(model, valid_loader, cfg)
        row = {
            "epoch": epoch,
            "train_loss": totals["loss"] / totals["n"],
            "train_nll": totals["nll"] / totals["n"],
            "train_kl": totals["kl"] / totals["n"],
            "valid_loss": valid["loss"],
            "valid_nll": valid["nll"],
            "valid_kl": valid["kl"],
        }
        history.append(row)
        if row["valid_nll"] < best_valid:
            best_valid = row["valid_nll"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"epoch={epoch} train_nll={row['train_nll']:.4f} valid_nll={row['valid_nll']:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def evaluate_loss(model: AGBMStudentT, loader: DataLoader, cfg: ExperimentConfig) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "nll": 0.0, "kl": 0.0, "n": 0}
    for x, y in loader:
        out = model.loss(x, y, cfg.mc_samples_eval)
        n = x.size(0)
        totals["loss"] += float(out["loss"].detach()) * n
        totals["nll"] += float(out["nll"].detach()) * n
        totals["kl"] += float(out["kl"].detach()) * n
        totals["n"] += n
    return {k: totals[k] / totals["n"] for k in ["loss", "nll", "kl"]}


@torch.no_grad()
def collect_predictions(model: AGBMStudentT, x: np.ndarray, y: np.ndarray, cfg: ExperimentConfig) -> dict[str, np.ndarray]:
    loader = make_loader(x, y, cfg.batch_size * 2, False)
    y_true: list[np.ndarray] = []
    mu_list: list[np.ndarray] = []
    scale_list: list[np.ndarray] = []
    df_list: list[np.ndarray] = []
    sample_list: list[np.ndarray] = []
    model.eval()
    for xb, yb in loader:
        out = model.forward(xb, cfg.mc_samples_eval)
        s = int(out["mc_samples"])
        b = int(out["batch_size"])
        mu = out["mu"].reshape(s, b, 1)
        scale = out["scale"].reshape(s, b, 1)
        df = out["df"].reshape(s, b, 1)
        dist = StudentT(df=df, loc=mu, scale=scale)
        samples = dist.sample((cfg.predictive_draws,)).reshape(cfg.predictive_draws * s, b, 1)
        y_true.append(yb.numpy())
        mu_list.append(mu.mean(0).numpy())
        scale_list.append(scale.mean(0).numpy())
        df_list.append(df.mean(0).numpy())
        sample_list.append(samples.permute(1, 0, 2).numpy())
    return {
        "y_true": np.concatenate(y_true, axis=0),
        "mu": np.concatenate(mu_list, axis=0),
        "scale": np.concatenate(scale_list, axis=0),
        "df": np.concatenate(df_list, axis=0),
        "samples": np.concatenate(sample_list, axis=0),
    }


def compute_metrics(pred: dict[str, np.ndarray]) -> dict[str, float]:
    y = pred["y_true"][:, 0]
    mu = pred["mu"][:, 0]
    samples = pred["samples"][:, :, 0]
    metrics = {
        "n_samples": float(len(y)),
        "mse": float(np.mean((y - mu) ** 2)),
        "mae": float(np.mean(np.abs(y - mu))),
        "directional_accuracy": float(np.mean(np.sign(y) == np.sign(mu))),
        "mean_df": float(np.mean(pred["df"][:, 0])),
        "mean_scale": float(np.mean(pred["scale"][:, 0])),
    }
    for level in [0.50, 0.80, 0.90, 0.95]:
        alpha = 1.0 - level
        lower = np.quantile(samples, alpha / 2, axis=1)
        upper = np.quantile(samples, 1.0 - alpha / 2, axis=1)
        metrics[f"coverage_{int(level * 100)}"] = float(np.mean((y >= lower) & (y <= upper)))
        metrics[f"avg_width_{int(level * 100)}"] = float(np.mean(upper - lower))
    for alpha in [0.01, 0.05]:
        var = np.quantile(samples, alpha, axis=1)
        metrics[f"var_{int(alpha * 100)}_breach_rate"] = float(np.mean(y <= var))
    pit = np.mean(samples <= y[:, None], axis=1)
    metrics["pit_mean"] = float(np.mean(pit))
    metrics["pit_std"] = float(np.std(pit))
    return metrics


def compute_baseline_metrics(y_train: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    mu = float(np.mean(y_train[:, 0]))
    sigma = float(np.std(y_train[:, 0]) or 1e-6)
    y = y_test[:, 0]
    return {
        "mse": float(np.mean((y - mu) ** 2)),
        "mae": float(np.mean(np.abs(y - mu))),
        "directional_accuracy": float(np.mean(np.sign(y) == np.sign(mu))),
        "gaussian_nll": float(np.mean(0.5 * np.log(2 * np.pi * sigma**2) + ((y - mu) ** 2) / (2 * sigma**2))),
    }


def save_plots(history: list[dict[str, float]], pred: dict[str, np.ndarray], feature_cols: list[str], model: AGBMStudentT, splits: dict[str, Any], cfg: ExperimentConfig) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    history_df = pd.DataFrame(history)
    history_df.to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    plt.figure(figsize=(8, 4))
    plt.plot(history_df["epoch"], history_df["train_nll"], label="train_nll")
    plt.plot(history_df["epoch"], history_df["valid_nll"], label="valid_nll")
    plt.xlabel("epoch")
    plt.ylabel("NLL")
    plt.title("AGBM-t training curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "training_curve.png", dpi=150)
    plt.close()

    y = pred["y_true"][:, 0]
    mu = pred["mu"][:, 0]
    plt.figure(figsize=(10, 4))
    plt.plot(y[-200:], label="true return", linewidth=1)
    plt.plot(mu[-200:], label="predicted mean", linewidth=1)
    plt.title("Test returns: true vs predicted mean")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "test_prediction_tail.png", dpi=150)
    plt.close()

    with torch.no_grad():
        sample_x = torch.tensor(splits["X_test"][: min(128, len(splits["X_test"]))], dtype=torch.float32)
        attn = model.forward(sample_x, 1)["interaction"].mean(0).numpy()
    plt.figure(figsize=(9, 8))
    plt.imshow(attn, aspect="auto")
    tick_idx = np.linspace(0, len(feature_cols) - 1, min(20, len(feature_cols))).astype(int)
    plt.xticks(tick_idx, [feature_cols[i] for i in tick_idx], rotation=90, fontsize=6)
    plt.yticks(tick_idx, [feature_cols[i] for i in tick_idx], fontsize=6)
    plt.colorbar(label="attention interaction")
    plt.title("Average feature interaction on test windows")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "attention_interaction_heatmap.png", dpi=150)
    plt.close()


def build_prediction_frame(pred: dict[str, np.ndarray], meta: pd.DataFrame) -> pd.DataFrame:
    samples = pred["samples"][:, :, 0]
    out = meta.copy()
    out["y_true"] = pred["y_true"][:, 0]
    out["mu"] = pred["mu"][:, 0]
    out["scale"] = pred["scale"][:, 0]
    out["df"] = pred["df"][:, 0]
    out["lower_05"] = np.quantile(samples, 0.05, axis=1)
    out["upper_95"] = np.quantile(samples, 0.95, axis=1)
    out["var_01"] = np.quantile(samples, 0.01, axis=1)
    out["var_05"] = np.quantile(samples, 0.05, axis=1)
    out["pit"] = np.mean(samples <= out["y_true"].to_numpy()[:, None], axis=1)
    return out


def make_report(cfg: ExperimentConfig, metadata: dict[str, Any], splits: dict[str, Any], metrics: dict[str, float], baseline: dict[str, float]) -> str:
    dropped = metadata["dropped_raw_columns"]
    feature_cols = metadata["feature_columns"]
    lines = [
        "# 삼성전자 AGBM-t 예측 실험 보고서",
        "",
        "## 요약",
        "- 데이터 소스: Supabase `market_data_daily_wide`",
        f"- 원본 기간: {metadata['date_min']} ~ {metadata['date_max']}",
        f"- 예측 대상: 삼성전자 다음 1거래일 로그수익률 (`{cfg.target_col}`)",
        f"- 원본 데이터 컬럼: {metadata['raw_data_columns']}개",
        f"- 결측률 50% 이하로 유지한 원본 컬럼: {len(metadata['kept_raw_columns'])}개",
        f"- 결측률 50% 초과로 제외한 원본 컬럼: {len(dropped)}개",
        f"- 변환 후 학습 feature: {len(feature_cols)}개",
        f"- window: {cfg.seq_len}일, horizon: {cfg.horizon}거래일",
        f"- split: train {len(splits['X_train'])}, valid {len(splits['X_valid'])}, test {len(splits['X_test'])}",
        "",
        "## 모델",
        "- 논문 초안의 AGBM-t 구조를 축소 구현했다.",
        "- Attention-guided Bayesian projection으로 feature-level uncertainty를 구성했다.",
        "- Windows CPU 환경 제약 때문에 Mamba block은 GRU sequence mixer fallback으로 대체했다.",
        "- 출력 head는 Student-t likelihood의 `mu`, `scale`, `df`를 예측한다.",
        "",
        "## 성능 지표",
        "| metric | AGBM-t | baseline |",
        "|---|---:|---:|",
        f"| MSE | {metrics['mse']:.8f} | {baseline['mse']:.8f} |",
        f"| MAE | {metrics['mae']:.8f} | {baseline['mae']:.8f} |",
        f"| Directional accuracy | {metrics['directional_accuracy']:.4f} | {baseline['directional_accuracy']:.4f} |",
        f"| NLL | {metrics['test_nll']:.6f} | {baseline['gaussian_nll']:.6f} gaussian |",
        "",
        "| calibration metric | value | target/reference |",
        "|---|---:|---:|",
        f"| Coverage 50% | {metrics['coverage_50']:.4f} | 0.50 |",
        f"| Coverage 80% | {metrics['coverage_80']:.4f} | 0.80 |",
        f"| Coverage 90% | {metrics['coverage_90']:.4f} | 0.90 |",
        f"| Coverage 95% | {metrics['coverage_95']:.4f} | 0.95 |",
        f"| VaR 1% breach | {metrics['var_1_breach_rate']:.4f} | 0.01 |",
        f"| VaR 5% breach | {metrics['var_5_breach_rate']:.4f} | 0.05 |",
        f"| PIT mean | {metrics['pit_mean']:.4f} | 0.50 |",
        f"| PIT std | {metrics['pit_std']:.4f} | 약 0.2887 |",
        f"| Mean Student-t df | {metrics['mean_df']:.4f} | 낮을수록 fat-tail |",
        "",
        "## 제외 컬럼",
        ", ".join(dropped),
        "",
        "## 산출물",
        "- `ML_models/v1_260702/agbm_samsung_experiment.ipynb`",
        "- `ML_models/v1_260702/agbm_samsung_outputs/training_history.csv`",
        "- `ML_models/v1_260702/agbm_samsung_outputs/predictions_test.csv`",
        "- `ML_models/v1_260702/agbm_samsung_outputs/metrics.json`",
        "- `ML_models/v1_260702/agbm_samsung_outputs/training_curve.png`",
        "- `ML_models/v1_260702/agbm_samsung_outputs/test_prediction_tail.png`",
        "- `ML_models/v1_260702/agbm_samsung_outputs/attention_interaction_heatmap.png`",
        "",
        "## 한계",
        "- 단일 종목 일봉 기반 실험이므로 논문에서 권장한 다중자산 대규모 패널 실험보다 표본 다양성이 작다.",
        "- pykrx 수급 컬럼은 결측률 50% 초과로 제외되었다.",
        "- 거래비용, 슬리피지, 포지션 제약을 반영한 투자전략 백테스트는 포함하지 않았다.",
    ]
    return "\n".join(lines) + "\n"


def make_notebook(report: str) -> dict[str, Any]:
    code = Path(__file__).name
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": ["# 삼성전자 AGBM-t 예측 실험\n", "\n", "Supabase wide table을 사용해 삼성전자 다음 1거래일 로그수익률을 예측합니다.\n"]},
        {"cell_type": "markdown", "metadata": {}, "source": ["## 실행 방법\n", "\n", f"아래 셀은 `{code}`의 동일 로직을 노트북에서 재실행합니다. 이미 생성된 결과는 `agbm_samsung_outputs/`에 저장되어 있습니다.\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "from pathlib import Path\n",
            "script = Path('ML_models/v1_260702/agbm_samsung_experiment.py')\n",
            "if not script.exists():\n",
            "    script = Path('agbm_samsung_experiment.py')\n",
            "%run $script\n",
        ]},
        {"cell_type": "markdown", "metadata": {}, "source": ["## 실험 보고서\n", "\n", report]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "from pathlib import Path\n",
            "import pandas as pd\n",
            "out = Path('ML_models/v1_260702/agbm_samsung_outputs')\n",
            "if not out.exists():\n",
            "    out = Path('agbm_samsung_outputs')\n",
            "pd.read_json(out / 'metrics.json', typ='series')\n",
        ]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "from IPython.display import Image, display\n",
            "for name in ['training_curve.png', 'test_prediction_tail.png', 'attention_interaction_heatmap.png']:\n",
            "    display(Image(filename=str(out / name)))\n",
        ]},
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig()
    set_seed(cfg.seed)
    df = load_wide_data()
    prepared, metadata = transform_wide_features(df, cfg)
    feature_cols = metadata["feature_columns"]
    splits = make_windows(prepared, feature_cols, cfg)
    model, history = train_model(splits, cfg, input_dim=len(feature_cols))
    test_loader = make_loader(splits["X_test"], splits["y_test"], cfg.batch_size * 2, False)
    test_loss = evaluate_loss(model, test_loader, cfg)
    pred = collect_predictions(model, splits["X_test"], splits["y_test"], cfg)
    metrics = compute_metrics(pred)
    metrics["test_nll"] = float(test_loss["nll"])
    metrics["test_loss"] = float(test_loss["loss"])
    metrics["test_kl"] = float(test_loss["kl"])
    baseline = compute_baseline_metrics(splits["y_train"], splits["y_test"])
    save_plots(history, pred, feature_cols, model, splits, cfg)

    pred_frame = build_prediction_frame(pred, splits["meta_test"])
    pred_frame.to_csv(OUTPUT_DIR / "predictions_test.csv", index=False)
    with (OUTPUT_DIR / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with (OUTPUT_DIR / "baseline_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(baseline, f, ensure_ascii=False, indent=2)
    with (OUTPUT_DIR / "experiment_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "config": asdict(cfg),
                "metadata": {
                    **metadata,
                    "missing_rate": {k: float(v) for k, v in metadata["missing_rate"].items()},
                },
                "split_sizes": {
                    "train": len(splits["X_train"]),
                    "valid": len(splits["X_valid"]),
                    "test": len(splits["X_test"]),
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    report = make_report(cfg, metadata, splits, metrics, baseline)
    REPORT_PATH.write_text(report, encoding="utf-8")
    NOTEBOOK_PATH.write_text(json.dumps(make_notebook(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH}")
    print(f"Wrote {REPORT_PATH}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

