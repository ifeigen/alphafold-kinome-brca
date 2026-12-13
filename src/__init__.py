"""Core computational pipeline for `alphafold-kinome-brca`."""

from pathlib import Path

SEED: int = 20261213
REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = REPO_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
CACHE_DIR: Path = DATA_DIR / "cache"
RESULTS_DIR: Path = REPO_ROOT / "results"
