from __future__ import annotations

import copy
import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def save_json(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dirs(config: dict[str, Any]) -> None:
    for key in ("results_dir", "figures_dir", "tables_dir", "checkpoints_dir"):
        Path(config["paths"][key]).mkdir(parents=True, exist_ok=True)


def get_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested in config, but torch.cuda is not available.")
    return device


def apply_debug_overrides(config: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(config)
    debug = cfg.get("debug", {})
    if not debug:
        return cfg

    cfg["experiment"]["network_scales"] = debug.get(
        "network_scales", cfg["experiment"]["network_scales"]
    )
    cfg["experiment"]["train_scales_satellites"] = debug.get(
        "train_scales_satellites", cfg["experiment"]["train_scales_satellites"]
    )
    cfg["experiment"]["interruption_probabilities"] = debug.get(
        "interruption_probabilities", cfg["experiment"]["interruption_probabilities"]
    )
    cfg["experiment"]["train_interruption_probabilities"] = debug.get(
        "train_interruption_probabilities",
        cfg["experiment"]["train_interruption_probabilities"],
    )
    cfg["experiment"]["interruption_trials"] = debug.get(
        "interruption_trials", cfg["experiment"].get("interruption_trials", 1)
    )
    cfg["snapshots"]["train_times_s"] = debug.get(
        "train_times_s", cfg["snapshots"]["train_times_s"]
    )
    cfg["snapshots"]["test_times_s"] = debug.get(
        "test_times_s", cfg["snapshots"]["test_times_s"]
    )
    cfg["training"]["epochs"] = debug.get("epochs", cfg["training"]["epochs"])
    cfg["training"]["destinations_per_snapshot"] = debug.get(
        "destinations_per_snapshot", cfg["training"]["destinations_per_snapshot"]
    )
    cfg["training"]["hidden_dim"] = debug.get("hidden_dim", cfg["training"]["hidden_dim"])
    cfg["evaluation"]["pairs_per_snapshot"] = debug.get(
        "pairs_per_snapshot", cfg["evaluation"]["pairs_per_snapshot"]
    )
    return cfg


def scale_pairs(scales: list[dict[str, int]]) -> list[tuple[int, int]]:
    return [(int(item["satellites"]), int(item["planes"])) for item in scales]


def stable_seed(*parts: object, modulo: int = 2**32) -> int:
    text = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % modulo


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]
