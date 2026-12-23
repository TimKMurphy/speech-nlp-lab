from __future__ import annotations

from pathlib import Path
import torch

def resolve_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
