from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

def load_config(path="configs/default.yaml"):
    with (ROOT / "configs/default.yaml").open() as f:
        cfg = yaml.safe_load(f)
    with (ROOT / path).open() as f:
        cfg.update(yaml.safe_load(f))
    return cfg
