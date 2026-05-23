from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

import networkx as nx
import numpy as np
import torch

from src.constellation import make_snapshot
from src.graph_builder import GraphPair, build_graph_pair, graph_density_summary
from src.utils import scale_pairs


LOGGER = logging.getLogger(__name__)


@dataclass
class GraphData:
    graph_id: str
    graph: nx.Graph
    nominal_graph: nx.Graph | None
    base_features: np.ndarray
    adj_norm: np.ndarray
    satellites: int
    planes: int
    time_s: float
    interruption_probability: float


@dataclass
class TrainingSample:
    graph_data: GraphData
    destination: int
    node_features: np.ndarray
    high_order_features: np.ndarray
    target_distances: np.ndarray
    loss_mask: np.ndarray


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    graph_data: GraphData
    source: int
    destination: int


def build_training_samples(config: dict, rng: np.random.Generator) -> list[TrainingSample]:
    samples: list[TrainingSample] = []
    train_scales = set(int(x) for x in config["experiment"]["train_scales_satellites"])
    scales = [
        (satellites, planes)
        for satellites, planes in scale_pairs(config["experiment"]["network_scales"])
        if satellites in train_scales
    ]
    probabilities = [float(p) for p in config["experiment"]["train_interruption_probabilities"]]
    destinations_per_snapshot = int(config["training"]["destinations_per_snapshot"])

    for satellites, planes in scales:
        for time_s in config["snapshots"]["train_times_s"]:
            for p_int in probabilities:
                graph_data = make_graph_data(
                    config=config,
                    satellites=satellites,
                    planes=planes,
                    time_s=float(time_s),
                    interruption_probability=p_int,
                    rng=rng,
                )
                destinations = sample_nodes(
                    graph_data.graph,
                    destinations_per_snapshot,
                    rng,
                    prefer_largest_component=True,
                )
                for dst in destinations:
                    samples.append(make_training_sample(graph_data, int(dst), config))

    LOGGER.info("Built %d training samples", len(samples))
    return samples


def make_graph_data(
    config: dict,
    satellites: int,
    planes: int,
    time_s: float,
    interruption_probability: float,
    rng: np.random.Generator,
    edge_failure_values: dict[tuple[int, int], float] | None = None,
) -> GraphData:
    constellation_cfg = config["constellation"]
    snapshot = make_snapshot(
        satellites=satellites,
        planes=planes,
        time_s=time_s,
        constellation_cfg=constellation_cfg,
    )
    pair: GraphPair = build_graph_pair(
        snapshot=snapshot,
        communication_range_km=float(constellation_cfg["communication_range_km"]),
        transmission_rate_bps=float(constellation_cfg["transmission_rate_bps"]),
        packet_size_bits=int(constellation_cfg["packet_size_bits"]),
        link_interruption_probability=float(interruption_probability),
        rng=rng,
        inter_plane_links_per_sat=int(constellation_cfg.get("inter_plane_links_per_sat", 1)),
        edge_failure_values=edge_failure_values,
    )
    graph = pair.observed_graph
    graph_id = f"n{satellites}_p{planes}_t{int(time_s)}_q{int(interruption_probability * 1000):03d}"
    summary = graph_density_summary(graph)
    LOGGER.debug("Graph %s summary: %s", graph_id, summary)
    return GraphData(
        graph_id=graph_id,
        graph=graph,
        nominal_graph=pair.nominal_graph,
        base_features=node_base_features(graph),
        adj_norm=normalized_adjacency(graph),
        satellites=satellites,
        planes=planes,
        time_s=time_s,
        interruption_probability=float(interruption_probability),
    )


def make_training_sample(graph_data: GraphData, destination: int, config: dict) -> TrainingSample:
    target, mask = shortest_hop_targets(
        graph_data.graph,
        destination,
        unreachable_distance=float(config["training"]["unreachable_distance"]),
    )
    if bool(config["training"].get("normalize_targets", True)):
        normalizer = max(float(config["training"]["unreachable_distance"]), 1.0)
        target = (target / normalizer).astype(np.float32)
    return TrainingSample(
        graph_data=graph_data,
        destination=destination,
        node_features=destination_node_features(graph_data, destination),
        high_order_features=high_order_destination_features(graph_data.graph, destination),
        target_distances=target,
        loss_mask=mask,
    )


def node_base_features(graph: nx.Graph) -> np.ndarray:
    return np.vstack([graph.nodes[node]["base_features"] for node in sorted(graph.nodes)]).astype(
        np.float32
    )


def destination_node_features(graph_data: GraphData, destination: int) -> np.ndarray:
    base = graph_data.base_features
    dest_indicator = np.zeros((base.shape[0], 1), dtype=np.float32)
    dest_indicator[destination, 0] = 1.0
    positions = np.vstack(
        [graph_data.graph.nodes[node]["position_km"] for node in sorted(graph_data.graph.nodes)]
    ).astype(np.float32)
    radius = float(np.linalg.norm(positions[destination]))
    relative = (positions[destination][None, :] - positions) / max(radius, 1.0)
    euclidean_distance = np.linalg.norm(relative, axis=1, keepdims=True).astype(np.float32)
    plane_ids = np.asarray(
        [graph_data.graph.nodes[node]["plane"] for node in sorted(graph_data.graph.nodes)],
        dtype=np.float32,
    )
    slot_ids = np.asarray(
        [graph_data.graph.nodes[node]["slot"] for node in sorted(graph_data.graph.nodes)],
        dtype=np.float32,
    )
    plane_delta = np.abs(plane_ids - plane_ids[destination])
    slot_delta = np.abs(slot_ids - slot_ids[destination])
    cyclic_plane_delta = np.minimum(plane_delta, graph_data.planes - plane_delta) / max(
        1, graph_data.planes
    )
    sats_per_plane = max(1, graph_data.satellites // graph_data.planes)
    cyclic_slot_delta = np.minimum(slot_delta, sats_per_plane - slot_delta) / sats_per_plane
    same_plane = (plane_ids == plane_ids[destination]).astype(np.float32)
    geometry = np.vstack([cyclic_plane_delta, cyclic_slot_delta, same_plane]).T.astype(np.float32)
    return np.concatenate(
        [
            base,
            dest_indicator,
            relative.astype(np.float32),
            euclidean_distance,
            geometry,
        ],
        axis=1,
    )


def high_order_destination_features(graph: nx.Graph, destination: int) -> np.ndarray:
    signal = np.zeros((graph.number_of_nodes(), 1), dtype=np.float32)
    signal[destination, 0] = 1.0
    two_hop_lengths = nx.single_source_shortest_path_length(graph, destination, cutoff=2)
    for node, distance in two_hop_lengths.items():
        if node == destination:
            signal[node, 0] = 1.0
        elif distance == 1:
            signal[node, 0] = 1.0
        elif distance == 2:
            signal[node, 0] = 0.5
    return signal


def shortest_hop_targets(
    graph: nx.Graph, destination: int, unreachable_distance: float
) -> tuple[np.ndarray, np.ndarray]:
    targets = np.full(graph.number_of_nodes(), unreachable_distance, dtype=np.float32)
    lengths = nx.single_source_shortest_path_length(graph, destination)
    for node, distance in lengths.items():
        targets[node] = min(float(distance), unreachable_distance)
    # Include unreachable nodes with the capped distance so the model learns to
    # avoid disconnected regions under link interruptions.
    mask = np.ones_like(targets, dtype=np.float32)
    return targets, mask


def normalized_adjacency(graph: nx.Graph) -> np.ndarray:
    nodes = sorted(graph.nodes)
    adjacency = nx.to_numpy_array(graph, nodelist=nodes, dtype=np.float32)
    adjacency += np.eye(adjacency.shape[0], dtype=np.float32)
    degrees = adjacency.sum(axis=1)
    inv_sqrt = np.power(np.maximum(degrees, 1.0), -0.5)
    return (inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]).astype(np.float32)


def tensors_from_sample(
    sample: TrainingSample, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        _tensor(sample.node_features, device),
        _tensor(sample.high_order_features, device),
        _tensor(sample.graph_data.adj_norm, device),
        _tensor(sample.target_distances, device),
        _tensor(sample.loss_mask, device),
    )


def tensors_for_destination(
    graph_data: GraphData, destination: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    node_features = destination_node_features(graph_data, destination)
    high_order = high_order_destination_features(graph_data.graph, destination)
    return (
        _tensor(node_features, device),
        _tensor(high_order, device),
        _tensor(graph_data.adj_norm, device),
    )


def _tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    # Some Windows PyTorch installations fail torch.from_numpy when the NumPy C
    # API cannot be initialized. Converting through lists is slower but robust.
    return torch.tensor(array.tolist(), device=device, dtype=torch.float32)


def sample_nodes(
    graph: nx.Graph,
    count: int,
    rng: np.random.Generator,
    prefer_largest_component: bool,
) -> list[int]:
    if graph.number_of_nodes() == 0 or count <= 0:
        return []
    candidates: Iterable[int]
    if prefer_largest_component and graph.number_of_edges() > 0:
        largest = max(nx.connected_components(graph), key=len)
        candidates = sorted(largest)
    else:
        candidates = sorted(graph.nodes)
    candidates_arr = np.asarray(list(candidates), dtype=np.int64)
    replace = len(candidates_arr) < count
    return [int(x) for x in rng.choice(candidates_arr, size=count, replace=replace)]


def sample_source_destination_pairs(
    graph: nx.Graph,
    count: int,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    if graph.number_of_nodes() < 2 or count <= 0:
        return []
    components = [sorted(c) for c in nx.connected_components(graph) if len(c) >= 2]
    if not components:
        nodes = np.asarray(sorted(graph.nodes), dtype=np.int64)
        return [(int(nodes[0]), int(nodes[-1]))]

    pairs: list[tuple[int, int]] = []
    for _ in range(count):
        component = components[int(rng.integers(0, len(components)))]
        src, dst = rng.choice(np.asarray(component, dtype=np.int64), size=2, replace=False)
        pairs.append((int(src), int(dst)))
    return pairs


def make_evaluation_cases(
    config: dict,
    satellites: int,
    planes: int,
    interruption_probability: float,
    rng: np.random.Generator,
) -> list[EvaluationCase]:
    cases: list[EvaluationCase] = []
    for time_s in config["snapshots"]["test_times_s"]:
        graph_data = make_graph_data(
            config=config,
            satellites=satellites,
            planes=planes,
            time_s=float(time_s),
            interruption_probability=interruption_probability,
            rng=rng,
        )
        pairs = sample_source_destination_pairs(
            graph_data.graph,
            int(config["evaluation"]["pairs_per_snapshot"]),
            rng,
        )
        for idx, (src, dst) in enumerate(pairs):
            cases.append(
                EvaluationCase(
                    case_id=f"{graph_data.graph_id}_pair{idx:04d}",
                    graph_data=graph_data,
                    source=src,
                    destination=dst,
                )
            )
    return cases
