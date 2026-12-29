from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"
WEIGHTS = ROOT / "weights"
DATASETS = {"amide": "Amide", "bioheart": "Bioheart"}
SEEDS = range(42, 47)
