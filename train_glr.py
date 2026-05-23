from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from tqdm import tqdm

from src.dataset import build_training_samples, tensors_from_sample
from src.models.glr import GLRModel
from src.utils import (
    apply_debug_overrides,
    ensure_dirs,
    get_device,
    load_config,
    save_json,
    set_seed,
    setup_logging,
)


LOGGER = logging.getLogger(__name__)


def train_glr(config: dict) -> tuple[GLRModel, dict]:
    ensure_dirs(config)
    set_seed(int(config["seed"]))
    rng = np.random.default_rng(int(config["seed"]))
    device = get_device(str(config["training"].get("device", "auto")))
    samples = build_training_samples(config, rng)
    if not samples:
        raise RuntimeError("No training samples were generated.")

    node_feature_dim = samples[0].node_features.shape[1]
    model = GLRModel(
        node_feature_dim=node_feature_dim,
        high_order_feature_dim=samples[0].high_order_features.shape[1],
        hidden_dim=int(config["training"]["hidden_dim"]),
        gcn_layers=int(config["training"]["gcn_layers"]),
        dropout=float(config["training"]["dropout"]),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    batch_size = int(config["training"]["batch_size"])
    epochs = int(config["training"]["epochs"])
    l2_lambda = float(config["training"].get("l2_lambda", 0.0))
    clip_norm = float(config["training"].get("gradient_clip_norm", 0.0))

    history: list[dict[str, float]] = []
    LOGGER.info("Training GLR on %d samples using device=%s", len(samples), device)
    for epoch in range(1, epochs + 1):
        rng.shuffle(samples)
        model.train()
        epoch_losses: list[float] = []
        progress = tqdm(
            range(0, len(samples), batch_size),
            desc=f"epoch {epoch}/{epochs}",
            leave=False,
        )
        for start in progress:
            batch = samples[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            batch_loss = torch.zeros((), device=device)
            for sample in batch:
                node_features, high_order, adj_norm, target, mask = tensors_from_sample(
                    sample, device
                )
                predicted = model(node_features, high_order, adj_norm)
                mse = ((predicted - target) ** 2 * mask).sum() / torch.clamp(mask.sum(), min=1.0)
                batch_loss = batch_loss + mse
            batch_loss = batch_loss / max(1, len(batch))
            if l2_lambda > 0.0:
                l2 = torch.zeros((), device=device)
                for param in model.parameters():
                    l2 = l2 + torch.sum(param**2)
                batch_loss = batch_loss + l2_lambda * l2
            batch_loss.backward()
            if clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            optimizer.step()
            value = float(batch_loss.detach().cpu())
            epoch_losses.append(value)
            progress.set_postfix(loss=f"{value:.4f}")

        mean_loss = float(np.mean(epoch_losses))
        history.append({"epoch": float(epoch), "loss": mean_loss})
        LOGGER.info("Epoch %d/%d | loss=%.5f", epoch, epochs, mean_loss)

    checkpoint_dir = Path(config["paths"]["checkpoints_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "glr_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "node_feature_dim": node_feature_dim,
            "high_order_feature_dim": samples[0].high_order_features.shape[1],
            "config": config,
        },
        checkpoint_path,
    )
    report = {
        "checkpoint": str(checkpoint_path),
        "training_samples": len(samples),
        "node_feature_dim": node_feature_dim,
        "history": history,
    }
    save_json(report, checkpoint_dir / "training_report.json")
    return model, report


def load_glr_model(config: dict, checkpoint_path: str | Path | None = None) -> GLRModel:
    device = get_device(str(config["training"].get("device", "auto")))
    path = Path(checkpoint_path or Path(config["paths"]["checkpoints_dir"]) / "glr_model.pt")
    checkpoint = torch.load(path, map_location=device)
    model = GLRModel(
        node_feature_dim=int(checkpoint["node_feature_dim"]),
        high_order_feature_dim=int(checkpoint["high_order_feature_dim"]),
        hidden_dim=int(config["training"]["hidden_dim"]),
        gcn_layers=int(config["training"]["gcn_layers"]),
        dropout=float(config["training"]["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    if args.debug:
        config = apply_debug_overrides(config)
    train_glr(config)


if __name__ == "__main__":
    main()
