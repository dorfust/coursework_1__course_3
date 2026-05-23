from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np

from src.constellation import EARTH_RADIUS_KM, Snapshot


SPEED_OF_LIGHT_KM_S = 299792.458


@dataclass(frozen=True)
class GraphPair:
    nominal_graph: nx.Graph
    observed_graph: nx.Graph


def build_graph_pair(
    snapshot: Snapshot,
    communication_range_km: float,
    transmission_rate_bps: float,
    packet_size_bits: int,
    link_interruption_probability: float,
    rng: np.random.Generator,
    inter_plane_links_per_sat: int = 1,
    edge_failure_values: dict[tuple[int, int], float] | None = None,
) -> GraphPair:
    nominal = _build_nominal_graph(
        snapshot=snapshot,
        communication_range_km=communication_range_km,
        transmission_rate_bps=transmission_rate_bps,
        packet_size_bits=packet_size_bits,
        inter_plane_links_per_sat=inter_plane_links_per_sat,
    )
    observed = nominal.copy()
    if link_interruption_probability > 0.0:
        interrupted_edges = [
            edge
            for edge in observed.edges
            if _edge_failure_value(edge, rng, edge_failure_values) < link_interruption_probability
        ]
        observed.remove_edges_from(interrupted_edges)
    observed.graph.update(nominal.graph)
    observed.graph["interruption_probability"] = float(link_interruption_probability)
    observed.graph["interrupted_edges"] = nominal.number_of_edges() - observed.number_of_edges()
    return GraphPair(nominal_graph=nominal, observed_graph=observed)


def _edge_failure_value(
    edge: tuple[int, int],
    rng: np.random.Generator,
    edge_failure_values: dict[tuple[int, int], float] | None,
) -> float:
    if edge_failure_values is None:
        return float(rng.random())
    src, dst = sorted(edge)
    return float(edge_failure_values[(src, dst)])


def _build_nominal_graph(
    snapshot: Snapshot,
    communication_range_km: float,
    transmission_rate_bps: float,
    packet_size_bits: int,
    inter_plane_links_per_sat: int,
) -> nx.Graph:
    graph = nx.Graph()
    cfg = snapshot.config
    graph.graph.update(
        {
            "time_s": snapshot.time_s,
            "satellites": cfg.satellites,
            "planes": cfg.planes,
            "sats_per_plane": cfg.sats_per_plane,
            "altitude_km": cfg.altitude_km,
            "inclination_deg": cfg.inclination_deg,
            "communication_range_km": communication_range_km,
        }
    )

    max_plane = max(1, cfg.planes - 1)
    max_slot = max(1, cfg.sats_per_plane - 1)
    radius = EARTH_RADIUS_KM + cfg.altitude_km
    for node in range(cfg.satellites):
        plane = int(snapshot.plane_ids[node])
        slot = int(snapshot.slot_ids[node])
        pos = snapshot.positions_km[node]
        graph.add_node(
            node,
            position_km=pos,
            plane=plane,
            slot=slot,
            base_features=np.asarray(
                [
                    pos[0] / radius,
                    pos[1] / radius,
                    pos[2] / radius,
                    np.sin(2.0 * np.pi * plane / max(1, cfg.planes)),
                    np.cos(2.0 * np.pi * plane / max(1, cfg.planes)),
                    np.sin(2.0 * np.pi * slot / max(1, cfg.sats_per_plane)),
                    np.cos(2.0 * np.pi * slot / max(1, cfg.sats_per_plane)),
                    plane / max_plane,
                    slot / max_slot,
                ],
                dtype=np.float32,
            ),
        )

    # Intra-plane ring links. The communication range check is kept strict to
    # make the approximation explicit and reproducible.
    for plane in range(cfg.planes):
        ids = np.where(snapshot.plane_ids == plane)[0]
        ordered = sorted(ids, key=lambda idx: int(snapshot.slot_ids[idx]))
        for idx, src in enumerate(ordered):
            dst = ordered[(idx + 1) % len(ordered)]
            _add_link_if_in_range(
                graph,
                int(src),
                int(dst),
                snapshot.positions_km,
                communication_range_km,
                transmission_rate_bps,
                packet_size_bits,
                link_type="intra-plane",
            )

    # Inter-plane links between nearest satellites in adjacent orbital planes.
    for plane in range(cfg.planes):
        next_plane = (plane + 1) % cfg.planes
        left = np.where(snapshot.plane_ids == plane)[0]
        right = np.where(snapshot.plane_ids == next_plane)[0]
        right_positions = snapshot.positions_km[right]
        for src in left:
            distances = np.linalg.norm(right_positions - snapshot.positions_km[src], axis=1)
            nearest_order = np.argsort(distances)[:inter_plane_links_per_sat]
            for nearest_idx in nearest_order:
                dst = int(right[nearest_idx])
                _add_link_if_in_range(
                    graph,
                    int(src),
                    dst,
                    snapshot.positions_km,
                    communication_range_km,
                    transmission_rate_bps,
                    packet_size_bits,
                    link_type="inter-plane",
                )
    return graph


def _add_link_if_in_range(
    graph: nx.Graph,
    src: int,
    dst: int,
    positions_km: np.ndarray,
    communication_range_km: float,
    transmission_rate_bps: float,
    packet_size_bits: int,
    link_type: str,
) -> None:
    if src == dst or graph.has_edge(src, dst):
        return
    distance_km = float(np.linalg.norm(positions_km[src] - positions_km[dst]))
    if distance_km > communication_range_km:
        return
    propagation_delay_s = distance_km / SPEED_OF_LIGHT_KM_S
    transmission_delay_s = packet_size_bits / transmission_rate_bps
    graph.add_edge(
        src,
        dst,
        distance_km=distance_km,
        propagation_delay_s=propagation_delay_s,
        transmission_delay_s=transmission_delay_s,
        delay_s=propagation_delay_s + transmission_delay_s,
        link_type=link_type,
    )


def graph_density_summary(graph: nx.Graph) -> dict[str, float]:
    components = nx.number_connected_components(graph)
    largest = max((len(c) for c in nx.connected_components(graph)), default=0)
    return {
        "nodes": float(graph.number_of_nodes()),
        "edges": float(graph.number_of_edges()),
        "components": float(components),
        "largest_component_nodes": float(largest),
        "avg_degree": float(np.mean([degree for _, degree in graph.degree()]))
        if graph.number_of_nodes()
        else 0.0,
    }
