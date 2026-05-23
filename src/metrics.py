from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from src.routing.common import RouteResult


def route_results_to_frame(results: list[RouteResult]) -> pd.DataFrame:
    rows = []
    for result in results:
        row = asdict(result)
        row["route"] = "-".join(str(node) for node in result.route)
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_metrics(
    rows: pd.DataFrame,
    group_cols: list[str],
    tbr_delay_col: str | None = None,
) -> pd.DataFrame:
    records: list[dict] = []
    for group_values, group in rows.groupby(group_cols + ["algorithm"], dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        record = dict(zip(group_cols + ["algorithm"], group_values))
        total = len(group)
        successful = int(group["success"].sum())
        success_group = group[group["success"]]
        record.update(
            {
                "total_packets": total,
                "successful_packets": successful,
                "packet_drop_rate": 1.0 - successful / total if total else np.nan,
                "success_rate": successful / total if total else np.nan,
                "avg_delay_s": float(success_group["delay_s"].mean())
                if successful
                else np.nan,
                "avg_successful_delay_s": float(success_group["delay_s"].mean())
                if successful
                else np.nan,
                "avg_hop_count": float(success_group["hop_count"].mean())
                if successful
                else np.nan,
                "avg_wall_time_s": float(group["wall_time_s"].mean()) if total else np.nan,
                "total_wall_time_s": float(group["wall_time_s"].sum()) if total else np.nan,
                "avg_shortest_path_calls": float(group["shortest_path_calls"].mean())
                if total
                else np.nan,
                "avg_gnn_forward_passes": float(group["gnn_forward_passes"].mean())
                if total
                else np.nan,
                "avg_visited_nodes": float(group["visited_nodes"].mean()) if total else np.nan,
            }
        )
        if "effective_delay_s" in group:
            record["avg_effective_delay_s"] = (
                float(group["effective_delay_s"].mean()) if total else np.nan
            )
        if "cost_proxy_units" in group:
            record["avg_cost_proxy_units"] = (
                float(group["cost_proxy_units"].mean()) if total else np.nan
            )
        if tbr_delay_col and tbr_delay_col in group:
            comparable = group[group["success"] & group[tbr_delay_col].notna()]
            stretch = comparable["delay_s"] / comparable[tbr_delay_col]
            record["avg_delay_stretch_vs_tbr"] = float(stretch.mean()) if len(stretch) else np.nan
        records.append(record)
    return pd.DataFrame.from_records(records).sort_values(group_cols + ["algorithm"])
