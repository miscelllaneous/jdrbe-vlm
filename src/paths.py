"""Centralized directory resolution.

`data/` (the licensed exam set) and `outputs/` (the raw per-cell responses) are
large and not redistributed, so they usually live OUTSIDE this tree. Point at
them with a `.env` at the repo root (or shell environment):

    DATA_DIR=/abs/path/to/jdrbe        # answers.csv, questions/, questions_en/<translator>/, images
    OUTPUTS_DIR=/abs/path/to/outputs   # {cell}/{vision|text}/{year}/{num}.txt

Unset keys fall back to `<repo>/data` and `<repo>/outputs`. `results/` (shipped
numbers, regeneration target) and `config/` (generated per-cell YAML) stay
in-tree and are NOT overridable. Use absolute paths in `.env`: a relative value
is resolved against the current working directory, not the repo root.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load .env if python-dotenv is available; degrade gracefully if not (shell env
# still works, .env is just not auto-loaded). dotenv is a declared dependency.
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ModuleNotFoundError:
    pass


def _resolve(env_key: str, default_name: str) -> Path:
    val = os.environ.get(env_key, "").strip()
    return Path(val).expanduser() if val else PROJECT_ROOT / default_name


DATA_DIR = _resolve("DATA_DIR", "data")        # overridable via .env
OUTPUTS_DIR = _resolve("OUTPUTS_DIR", "outputs")  # overridable via .env
RESULTS_DIR = PROJECT_ROOT / "results"          # in-tree (shipped numbers)
CONFIGS_DIR = PROJECT_ROOT / "config"           # in-tree (generated YAML)
ANSWERS_CSV = DATA_DIR / "answers.csv"
