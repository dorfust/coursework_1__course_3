from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate import evaluate_glr_and_baselines
from src.plots import save_all_figures
from src.utils import apply_debug_overrides, ensure_dirs, load_config, setup_logging
from train_glr import train_glr


LOGGER = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GLR satellite routing experiments.")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--debug", action="store_true", help="Run a small smoke-test experiment.")
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    if args.debug:
        LOGGER.info("Applying debug overrides")
        config = apply_debug_overrides(config)
    ensure_dirs(config)

    model, report = train_glr(config)
    LOGGER.info("Saved GLR checkpoint to %s", report["checkpoint"])
    outputs = evaluate_glr_and_baselines(config, model)
    save_all_figures(
        metrics_by_interruption=outputs["metrics_by_interruption"],
        metrics_by_scale=outputs["metrics_by_scale"],
        computational_cost=outputs["computational_cost"],
        figures_dir=config["paths"]["figures_dir"],
        interruption_delay_metric=str(
            config.get("plots", {}).get("interruption_delay_metric", "avg_effective_delay_s")
        ),
        scale_delay_metric=str(config.get("plots", {}).get("scale_delay_metric", "avg_delay_s")),
        cost_metric=str(config.get("plots", {}).get("cost_metric", "avg_cost_proxy_units")),
        save_diagnostic_figures=bool(config.get("plots", {}).get("save_diagnostic_figures", False)),
    )
    LOGGER.info(
        "Done. Tables: %s | Figures: %s",
        config["paths"]["tables_dir"],
        config["paths"]["figures_dir"],
    )


if __name__ == "__main__":
    main()
