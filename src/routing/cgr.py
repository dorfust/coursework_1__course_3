from __future__ import annotations

import time

import networkx as nx

from src.routing.common import RouteResult, route_delay_s


class CGRRouter:
    """Simplified Contact Graph Routing approximation.

    A route is planned by Dijkstra over the nominal contact plan. Real forwarding
    is checked against the observed graph with random link interruptions.
    """

    name = "CGR"

    def route(
        self,
        contact_plan_graph: nx.Graph,
        observed_graph: nx.Graph,
        source: int,
        destination: int,
        max_hops: int,
    ) -> RouteResult:
        start = time.perf_counter()
        try:
            path = nx.shortest_path(contact_plan_graph, source, destination, weight="delay_s")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return RouteResult(
                algorithm=self.name,
                source=source,
                destination=destination,
                route=[source],
                success=False,
                delay_s=0.0,
                hop_count=0,
                wall_time_s=time.perf_counter() - start,
                drop_reason="no_contact_plan_path",
                shortest_path_calls=1,
                visited_nodes=1,
            )

        if len(path) - 1 > max_hops:
            return RouteResult(
                algorithm=self.name,
                source=source,
                destination=destination,
                route=list(path[: max_hops + 1]),
                success=False,
                delay_s=0.0,
                hop_count=max_hops,
                wall_time_s=time.perf_counter() - start,
                drop_reason="max_hops",
                shortest_path_calls=1,
                visited_nodes=len(set(path[: max_hops + 1])),
            )

        walked = [int(path[0])]
        for src, dst in zip(path[:-1], path[1:]):
            if not observed_graph.has_edge(src, dst):
                return RouteResult(
                    algorithm=self.name,
                    source=source,
                    destination=destination,
                    route=walked,
                    success=False,
                    delay_s=0.0,
                    hop_count=max(0, len(walked) - 1),
                    wall_time_s=time.perf_counter() - start,
                    drop_reason="contact_link_interrupted",
                    shortest_path_calls=1,
                    visited_nodes=len(set(walked)),
                )
            walked.append(int(dst))

        return RouteResult(
            algorithm=self.name,
            source=source,
            destination=destination,
            route=walked,
            success=True,
            delay_s=route_delay_s(observed_graph, walked),
            hop_count=max(0, len(walked) - 1),
            wall_time_s=time.perf_counter() - start,
            shortest_path_calls=1,
            visited_nodes=len(set(walked)),
        )
