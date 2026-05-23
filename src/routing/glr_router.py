from __future__ import annotations

import time

import networkx as nx
import torch

from src.dataset import GraphData, tensors_for_destination
from src.models.glr import GLRModel
from src.routing.common import RouteResult, route_delay_s


class GLRRouter:
    name = "GLR"

    def __init__(self, model: GLRModel, device: torch.device):
        self.model = model
        self.device = device

    @torch.no_grad()
    def route(
        self,
        graph_data: GraphData,
        source: int,
        destination: int,
        max_hops: int,
    ) -> RouteResult:
        start = time.perf_counter()
        graph: nx.Graph = graph_data.graph
        current = source
        route = [source]
        forward_passes = 0

        self.model.eval()
        predicted = None
        if source != destination:
            node_features, high_order, adj_norm = tensors_for_destination(
                graph_data, destination, self.device
            )
            predicted = self.model(node_features, high_order, adj_norm).detach().cpu()
            forward_passes = 1

        while current != destination and len(route) <= max_hops:
            neighbors = list(graph.neighbors(current))
            if not neighbors:
                return RouteResult(
                    algorithm=self.name,
                    source=source,
                    destination=destination,
                    route=route,
                    success=False,
                    delay_s=0.0,
                    hop_count=max(0, len(route) - 1),
                    wall_time_s=time.perf_counter() - start,
                    drop_reason="no_available_neighbor",
                    gnn_forward_passes=forward_passes,
                    visited_nodes=len(set(route)),
                )

            if destination in neighbors:
                next_hop = destination
                route.append(int(next_hop))
                current = int(next_hop)
                continue
            if predicted is None:
                raise RuntimeError("GLR predictions were not computed for a non-trivial route.")
            unvisited = [node for node in neighbors if node not in route]
            candidates = unvisited if unvisited else neighbors
            next_hop = min(
                candidates,
                key=lambda node: (float(predicted[node]), float(graph[current][node]["delay_s"])),
            )
            route.append(int(next_hop))
            current = int(next_hop)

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
            gnn_forward_passes=forward_passes,
            visited_nodes=len(set(route)),
        )
