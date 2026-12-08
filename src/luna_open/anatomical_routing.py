"""Fixed anatomical routing for AnimatorV3, separate from identity embeddings.

Fill missing labels by shortest mesh-edge distance in the neutral template
(metres). Transfer the completed labels through fixed query-to-vertex indices;
never use predicted Gaussian means or driving poses to determine membership.
"""
from dataclasses import dataclass
import heapq

import numpy as np
import torch

from .identity_v2_body import anatomical_tables


@dataclass(frozen=True)
class AnatomicalRouting:
    # Contiguous indices into part_names. All tensors are detached CPU tables.
    gaussian_part_ids: torch.Tensor
    query_vertex_indices: torch.Tensor
    part_names: tuple[str, ...]
    # Original identity label IDs retained here for audit, not embedding lookup.
    completed_vertex_labels: torch.Tensor
    repairs: tuple[dict, ...]


def complete_vertex_labels(labels, vertices, faces):
    """Copy labels, replacing only zero entries using original labelled seeds.

    A disconnected component without any labelled seed is an error. Equal
    distance candidates use the smaller source vertex index. Triangle-edge
    shortest paths approximate surface geodesics without jumping across folds.
    """
    labels = torch.as_tensor(labels).detach().cpu()
    if labels.ndim != 1 or labels.dtype != torch.long or (labels < 0).any():
        raise ValueError('Expected nonnegative integer vertex labels')
    vertices = torch.as_tensor(vertices).detach().cpu().double().numpy()
    faces_tensor = torch.as_tensor(faces).detach().cpu()
    if vertices.shape != (len(labels), 3) or not np.isfinite(vertices).all():
        raise ValueError('Invalid template vertex coordinates')
    if faces_tensor.ndim != 2 or faces_tensor.shape[1] != 3 or faces_tensor.dtype not in (torch.int32, torch.int64):
        raise ValueError('Expected integer triangular faces')
    faces = faces_tensor.numpy()
    if faces.size and (faces.min() < 0 or faces.max() >= len(labels)):
        raise ValueError('Face vertex index outside template')
    result = labels.clone()
    missing = (labels == 0).nonzero().flatten().tolist()
    if not missing:
        return result, ()
    edges = [set() for _ in labels]
    for a, b, c in faces.tolist():
        edges[a].update((b, c))
        edges[b].update((a, c))
        edges[c].update((a, b))
    graph = [[(j, float(np.linalg.norm(vertices[i] - vertices[j])))
              for j in sorted(neighbours) if j != i]
             for i, neighbours in enumerate(edges)]
    repairs = []
    for start in missing:
        distances = {start: 0.0}
        queue = [(0.0, start)]
        best = None
        while queue:
            distance, vertex = heapq.heappop(queue)
            if distance != distances[vertex]:
                continue
            if best is not None and distance > best[0]:
                break
            if labels[vertex] > 0:
                best = min(best, (distance, vertex)) if best is not None else (distance, vertex)
            # Keep visiting equal-distance nodes for deterministic zero-edge ties.
            for neighbour, length in graph[vertex]:
                candidate = distance + length
                if candidate < distances.get(neighbour, float('inf')):
                    distances[neighbour] = candidate
                    heapq.heappush(queue, (candidate, neighbour))
        if best is None:
            raise ValueError(f'Unlabelled mesh component at vertex {start} has no labelled seed')
        distance, source = best
        result[start] = labels[source]
        repairs.append(dict(vertex=start, source_vertex=source, distance_m=distance,
                            label_id=int(labels[source])))
    return result, tuple(repairs)


def build_anatomical_routing(segmentation, vertices, faces, query_vertex_indices=None):
    """Build the V3 table without changing the identity model's label buffers."""
    labels, _, _, names = anatomical_tables(segmentation, count=len(vertices))
    completed, repairs = complete_vertex_labels(labels, vertices, faces)
    if query_vertex_indices is None:
        indices = torch.arange(len(labels))
    else:
        indices = torch.as_tensor(query_vertex_indices).detach().cpu().clone()
    if (indices.ndim != 1 or indices.dtype != torch.long or not indices.numel()
            or indices.min() < 0 or indices.max() >= len(labels)):
        raise ValueError('Invalid fixed Gaussian-to-vertex mapping')
    inherited = completed[indices]
    active, compact = torch.unique(inherited, sorted=True, return_inverse=True)
    if (active == 0).any():
        raise ValueError('V3 routing must not contain an unlabelled part')
    repairs = tuple(dict(row, part=names[row['label_id']]) for row in repairs)
    return AnatomicalRouting(compact, indices, tuple(names[i] for i in active.tolist()),
                             completed, repairs)
