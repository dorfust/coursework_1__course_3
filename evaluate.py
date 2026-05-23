from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

from src.dataset import EvaluationCase, make_graph_data, sample_source_destination_pairs
from src.metrics import aggregate_metrics, route_results_to_frame
from src.models.glr import GLRModel
from src.routing import CGRRouter, GLRRouter, TBRRouter, TSRRouter
from src.routing.common import RouteResult
from src.utils import (
    apply_debug_overrides,
    ensure_dirs,
    get_device,
    load_config,
    scale_pairs,
    set_seed,
    setup_logging,
    stable_seed,
)
from train_glr import load_glr_model


LOGGER = logging.getLogger(__name__)


def evaluate_glr_and_baselines(config: dict, model: GLRModel) -> dict[str, pd.DataFrame]:
    ensure_dirs(config)
    set_seed(int(config["seed"]))
    device = get_device(str(config["training"].get("device", "auto")))
    glr = GLRRouter(model=model, device=device)
    tbr = TBRRouter()
    tsr = TSRRouter()
    cgr = CGRRouter()

    interruption_rows: list[pd.DataFrame] = []
    scale_rows: list[pd.DataFrame] = []

    base_scale = scale_pairs(config["experiment"]["network_scales"])[0]
    interruption_trials = int(config["experiment"].get("interruption_trials", 1))
    base_demands = _make_demands_by_time(config, base_scale[0], base_scale[1])
    base_failures = _make_failure_values_by_time_and_trial(
        config, base_scale[0], base_scale[1], interruption_trials
    )
    for p_int in config["experiment"]["interruption_probabilities"]:
        cases = _make_cases_for_probability(
            config=config,
            satellites=base_scale[0],
            planes=base_scale[1],
            interruption_probability=float(p_int),
            demands_by_time=base_demands,
            failures_by_time_and_trial=base_failures,
        )
        frame = _evaluate_cases(config, cases, glr, tbr, tsr, cgr)
        frame["experiment"] = "interruption"
        frame["interruption_probability"] = float(p_int)
        interruption_rows.append(frame)
        LOGGER.info("Evaluated interruption probability %.2f%%", float(p_int) * 100.0)

    scale_p = float(config["experiment"]["scale_interruption_probability"])
    for satellites, planes in scale_pairs(config["experiment"]["network_scales"]):
        demands = _make_demands_by_time(config, satellites, planes)
        failures = _make_failure_values_by_time_and_trial(
            config, satellites, planes, interruption_trials
        )
        cases = _make_cases_for_probability(
            config=config,
            satellites=satellites,
            planes=planes,
            interruption_probability=scale_p,
            demands_by_time=demands,
            failures_by_time_and_trial=failures,
        )
        frame = _evaluate_cases(config, cases, glr, tbr, tsr, cgr)
        frame["experiment"] = "scale"
        frame["satellites"] = satellites
        frame["planes"] = planes
        frame["interruption_probability"] = scale_p
        scale_rows.append(frame)
        LOGGER.info("Evaluated scale N=%d", satellites)

    interruption_detail = pd.concat(interruption_rows, ignore_index=True)
    scale_detail = pd.concat(scale_rows, ignore_index=True)
    interruption_detail = _add_tbr_reference(interruption_detail)
    scale_detail = _add_tbr_reference(scale_detail)

    metrics_by_interruption = aggregate_metrics(
        interruption_detail,
        ["interruption_probability"],
        tbr_delay_col="tbr_delay_s",
    )
    metrics_by_scale = aggregate_metrics(
        scale_detail,
        ["satellites", "planes", "interruption_probability"],
        tbr_delay_col="tbr_delay_s",
    )
    computational_cost = metrics_by_scale[
        [
            "satellites",
            "planes",
            "algorithm",
            "avg_cost_proxy_units",
            "avg_wall_time_s",
            "total_wall_time_s",
            "avg_shortest_path_calls",
            "avg_gnn_forward_passes",
            "avg_visited_nodes",
        ]
    ].copy()

    tables_dir = Path(config["paths"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    metrics_by_interruption.to_csv(tables_dir / "metrics_by_interruption.csv", index=False)
    metrics_by_scale.to_csv(tables_dir / "metrics_by_scale.csv", index=False)
    computational_cost.to_csv(tables_dir / "computational_cost.csv", index=False)
    interruption_detail.to_csv(tables_dir / "packet_level_interruption.csv", index=False)
    scale_detail.to_csv(tables_dir / "packet_level_scale.csv", index=False)

    return {
        "metrics_by_interruption": metrics_by_interruption,
        "metrics_by_scale": metrics_by_scale,
        "computational_cost": computational_cost,
        "packet_level_interruption": interruption_detail,
        "packet_level_scale": scale_detail,
    }


def _make_demands_by_time(
    config: dict,
    satellites: int,
    planes: int,
) -> dict[float, list[tuple[int, int]]]:
    demands: dict[float, list[tuple[int, int]]] = {}
    for time_s in config["snapshots"]["test_times_s"]:
        local_rng = np.random.default_rng(
            stable_seed(config["seed"], "demands", satellites, planes, time_s)
        )
        graph_data = make_graph_data(
            config=config,
            satellites=satellites,
            planes=planes,
            time_s=float(time_s),
            interruption_probability=0.0,
            rng=local_rng,
        )
        demands[float(time_s)] = sample_source_destination_pairs(
            graph_data.graph,
            int(config["evaluation"]["pairs_per_snapshot"]),
            local_rng,
        )
    return demands


def _make_failure_values_by_time_and_trial(
    config: dict,
    satellites: int,
    planes: int,
    trials: int,
) -> dict[tuple[float, int], dict[tuple[int, int], float]]:
    values: dict[tuple[float, int], dict[tuple[int, int], float]] = {}
    for time_s in config["snapshots"]["test_times_s"]:
        for trial in range(trials):
            local_rng = np.random.default_rng(
                stable_seed(config["seed"], "failures", satellites, planes, time_s, trial)
            )
            nominal = make_graph_data(
                config=config,
                satellites=satellites,
                planes=planes,
                time_s=float(time_s),
                interruption_probability=0.0,
                rng=local_rng,
            ).graph
            values[(float(time_s), trial)] = {
                tuple(sorted(edge)): float(local_rng.random()) for edge in nominal.edges
            }
    return values


def _make_cases_for_probability(
    config: dict,
    satellites: int,
    planes: int,
    interruption_probability: float,
    demands_by_time: dict[float, list[tuple[int, int]]],
    failures_by_time_and_trial: dict[tuple[float, int], dict[tuple[int, int], float]],
) -> list[EvaluationCase]:
    cases: list[EvaluationCase] = []
    trials = int(config["experiment"].get("interruption_trials", 1))
    for time_s in config["snapshots"]["test_times_s"]:
        for trial in range(trials):
            local_rng = np.random.default_rng(
                stable_seed(
                    config["seed"],
                    "graph",
                    satellites,
                    planes,
                    time_s,
                    trial,
                    interruption_probability,
                )
            )
            graph_data = make_graph_data(
                config=config,
                satellites=satellites,
                planes=planes,
                time_s=float(time_s),
                interruption_probability=interruption_probability,
                rng=local_rng,
                edge_failure_values=failures_by_time_and_trial[(float(time_s), trial)],
            )
            for idx, (src, dst) in enumerate(demands_by_time[float(time_s)]):
                cases.append(
                    EvaluationCase(
                        case_id=(
                            f"{graph_data.graph_id}_trial{trial:02d}_pair{idx:04d}"
                        ),
                        graph_data=graph_data,
                        source=src,
                        destination=dst,
                    )
                )
    return cases


def _evaluate_cases(
    config: dict,
    cases: list[EvaluationCase],
    glr: GLRRouter,
    tbr: TBRRouter,
    tsr: TSRRouter,
    cgr: CGRRouter,
) -> pd.DataFrame:
    results: list[RouteResult] = []
    max_factor = float(config["experiment"].get("max_hops_factor", 2.0))
    for case in cases:
        graph_data = case.graph_data
        max_hops = max(1, int(max_factor * graph_data.graph.number_of_nodes()))
        observed = graph_data.graph
        nominal = graph_data.nominal_graph or observed
        timeout_delay_s = _timeout_delay_s(
            observed,
            max_hops=max_hops,
            timeout_factor=float(config["evaluation"].get("drop_timeout_hops_factor", 2.0)),
        )
        for result in (
            glr.route(graph_data, case.source, case.destination, max_hops),
            tbr.route(observed, case.source, case.destination, max_hops),
            cgr.route(nominal, observed, case.source, case.destination, max_hops),
            tsr.route(nominal, observed, case.source, case.destination, max_hops),
        ):
            cost_proxy_units = _cost_proxy_units(result, graph_data, config)
            result.metadata.update(
                {
                    "case_id": case.case_id,
                    "satellites": graph_data.satellites,
                    "planes": graph_data.planes,
                    "time_s": graph_data.time_s,
                    "interruption_probability": graph_data.interruption_probability,
                    "timeout_delay_s": timeout_delay_s,
                    "cost_proxy_units": cost_proxy_units,
                }
            )
            results.append(result)

    frame = route_results_to_frame(results)
    meta = pd.json_normalize(frame.pop("metadata"))
    combined = pd.concat([frame, meta], axis=1)
    combined["effective_delay_s"] = np.where(
        combined["success"],
        combined["delay_s"],
        combined["timeout_delay_s"],
    )
    return combined


def _timeout_delay_s(observed_graph, max_hops: int, timeout_factor: float) -> float:
    edge_delays = [float(data["delay_s"]) for _, _, data in observed_graph.edges(data=True)]
    if not edge_delays:
        return 0.0
    return float(timeout_factor * max_hops * np.median(edge_delays))


def _cost_proxy_units(result: RouteResult, graph_data, config: dict) -> float:
    cfg = config.get("cost_proxy", {})
    gnn_weight = float(cfg.get("gnn_forward_weight", 1.0))
    hop_weight = float(cfg.get("hop_decision_weight", 0.0))
    cgr_multiplier = float(cfg.get("cgr_contact_plan_multiplier", 1.0))
    nodes = max(2, int(graph_data.graph.number_of_nodes()))
    observed_edges = max(1, int(graph_data.graph.number_of_edges()))
    nominal_edges = max(
        observed_edges,
        int(graph_data.nominal_graph.number_of_edges()) if graph_data.nominal_graph else observed_edges,
    )
    # Proxy for a Dijkstra-like graph search. The value is scaled down only to
    # keep the plotted units readable; relative scaling with E log V is kept.
    observed_search = observed_edges * np.log2(nodes) / 1000.0
    nominal_search = nominal_edges * np.log2(nodes) / 1000.0

    if result.algorithm == "GLR":
        return result.gnn_forward_passes * gnn_weight + result.hop_count * hop_weight
    if result.algorithm == "CGR":
        return result.shortest_path_calls * nominal_search * cgr_multiplier
    if result.algorithm == "TSR":
        return result.shortest_path_calls * nominal_search + result.hop_count * hop_weight
    return result.shortest_path_calls * observed_search + result.hop_count * hop_weight


def _add_tbr_reference(frame: pd.DataFrame) -> pd.DataFrame:
    key_cols = ["case_id", "source", "destination"]
    tbr = frame[frame["algorithm"] == "TBR"][key_cols + ["success", "delay_s"]].rename(
        columns={"success": "tbr_success", "delay_s": "tbr_delay_s"}
    )
    merged = frame.merge(tbr, on=key_cols, how="left")
    merged.loc[~merged["tbr_success"].fillna(False), "tbr_delay_s"] = np.nan
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    if args.debug:
        config = apply_debug_overrides(config)
    model = load_glr_model(config, args.checkpoint)
    evaluate_glr_and_baselines(config, model)


if __name__ == "__main__":
    main()
