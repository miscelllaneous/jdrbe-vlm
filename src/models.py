"""Model path resolution.

Config YAMLs store HuggingFace model names (e.g. "Qwen/Qwen3.5-27B").
If MODEL_DIR is set in the environment (or .env), the code checks
{MODEL_DIR}/{model_name} for a local copy before falling back to HF.

"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def resolve_model_path(model_name: str) -> str:
    """Resolve a model name to a local path if MODEL_DIR is set and the path exists."""
    model_dir = os.environ.get("MODEL_DIR", "")
    if model_dir:
        local_path = Path(model_dir) / model_name
        if local_path.exists():
            return str(local_path)
        # org/model → model (flat layout)
        basename = Path(model_name).name
        if basename != model_name:
            flat_path = Path(model_dir) / basename
            if flat_path.exists():
                return str(flat_path)
    return model_name
