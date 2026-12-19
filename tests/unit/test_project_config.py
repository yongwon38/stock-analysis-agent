import yaml
from pathlib import Path

CONFIG = Path("config")

def load(name):
    return yaml.safe_load((CONFIG / name).read_text(encoding="utf-8"))

def test_stage_starts_at_research():
    data = load("stage.yaml")
    assert data["stage"] == "S0"
    assert data["updated_by"] == "user"

def test_promotion_criteria_values_are_unset():
    data = load("promotion_criteria.yaml")
    for stage in ("S0_to_S1", "S1_to_S2", "S2_to_S3", "S3_to_S4"):
        assert stage in data
        assert all(v is None for v in data[stage].values()), stage

def test_risk_limits_values_are_unset():
    data = load("risk_limits.yaml")
    for key in ("max_daily_loss_pct", "max_position_weight_pct", "max_order_value_krw",
                "max_orders_per_day", "allowed_symbols", "s3_capital_krw"):
        assert key in data and data[key] is None, key

def test_research_docs_copied():
    assert Path("docs/research/tchin_v2/T-CHIN_v2_개발및실험명세.md").stat().st_size > 10_000

def test_gitignore_covers_local_state():
    text = Path(".gitignore").read_text(encoding="utf-8")
    for pattern in ("config/KILL_SWITCH", "*.pt", "*.ckpt", "experiments/**/artifacts/"):
        assert pattern in text
