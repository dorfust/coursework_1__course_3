from __future__ import annotations

import time

import networkx as nx

from src.routing.common import RouteResult, route_delay_s


class TBRRouter:
    """Repeated shortest-path oracle on the observed graph.

    The paper's exhaustive temporal brute-force is not computationally practical
    for the graph sizes used here, so this router is an explicit oracle
    approximation: at every hop it recomputes the best currently available path.
    """

    name = "TBR"

    def route(self, graph: nx.Graph, source: int, destination: int, max_hops: int) -> RouteResult:
        start = time.perf_counter()
        current = source
        route = [source]
        calls = 0

        while current != destination and len(route) <= max_hops:
            calls += 1
            try:
                path = nx.shortest_path(graph, current, destination, weight="delay_s")
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                return RouteResult(
                    algorithm=self.name,
                    source=source,
                    destination=destination,
                    route=route,
                    success=False,
                    delay_s=0.0,
                    hop_count=max(0, len(route) - 1),
                    wall_time_s=time.perf_counter() - start,
                    drop_reason="no_path",
                    shortest_path_calls=calls,
                    visited_nodes=len(set(route)),
                )
            if len(path) < 2:
                break
            current = int(path[1])
            route.append(current)

        success = current == destination
        return RouteResult(
            algorithm=self.name,
            source=source,
            destination=destination,
            route=route,
            success=success,
            delay_s=route_delay_s(graph, route) if success else 0.0,
            hop_count=max(0, len(route) - 1),
            wall_time_s=time.perf_counter() - start,
            drop_reason=None if success else "max_hops",
            shortest_path_calls=calls,
            visited_nodes=len(set(route)),
        )
