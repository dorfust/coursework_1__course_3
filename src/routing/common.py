from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RouteResult:
    algorithm: str
    source: int
    destination: int
    route: list[int]
    success: bool
    delay_s: float
    hop_count: int
    wall_time_s: float
    drop_reason: str | None = None
    shortest_path_calls: int = 0
    gnn_forward_passes: int = 0
    visited_nodes: int = 0
    metadata: dict[str, float | int | str] = field(default_factory=dict)


def route_delay_s(graph, route: list[int]) -> float:
    delay = 0.0
    for src, dst in zip(route[:-1], route[1:]):
        delay += float(graph[src][dst]["delay_s"])
    return delay
