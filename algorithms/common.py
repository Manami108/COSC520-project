"""Common utility functions for nearest-neighbour search algorithms.

Includes vector preprocessing, distance computation,
distance conversion, and nearest-neighbour selection.
"""

from __future__ import annotations
import numpy as np


def prepare_vectors(values: np.ndarray, metric: str, *, normalize: bool = True) -> np.ndarray:
    """Prepare and validate input vectors for distance computation.

    Input: values (1D or 2D array), metric (distance metric), normalize (whether to normalize
        vectors for cosine distance).
    Output: Contiguous 2D float32 array of valid vectors.
    """
    # Validate the selected distance metric.
    if metric not in {"euclidean", "cosine"}:
        raise ValueError("metric must be 'euclidean' or 'cosine'")

    # Convert input vectors into a 2D float32 array.
    # Input: Single vector or matrix of vectors.
    # Output: Array of shape (n, d), where n is the number of vectors and d is the dimensionality.
    a = np.asarray(values, dtype=np.float32)

    # Ensure that all vectors are nonempty and contain finite values.
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2 or a.size == 0 or not np.isfinite(a).all():
        raise ValueError("Vectors must be a nonempty finite 1D/2D array")
    # Apply L2 normalization for cosine distance.
    # Input: Matrix of vectors.
    # Output: Unit-length vectors.
    if metric == "cosine" and normalize:
        # L2 norm: ||x||_2 = sqrt(sum(x_i^2))
        norms = np.linalg.norm(a, axis=1, keepdims=True)
        # Reject zero vectors because cosine distance is undefined.
        if np.any(norms == 0):
            raise ValueError("Cosine distance is undefined for zero vectors")
        # L2 normalization: x_normalized = x / ||x||_2
        a = a / norms
    return np.ascontiguousarray(a, dtype=np.float32)


def distances_to_query(vectors: np.ndarray, query: np.ndarray, metric: str) -> np.ndarray:
    """Compute distances between a query and a collection of vectors.

    Input: vectors (n x d matrix), query (d-dimensional vector), metric (Euclidean or cosine
        distance).
    Output: Array of n squared Euclidean or cosine distances.
    """
    if metric == "euclidean":
        # Compute the element-wise difference between each vector and the query.
        # Formula: delta = x - q
        delta = vectors - query
        return np.einsum("ij,ij->i", delta, delta).astype(np.float32)
    # Cosine distance: d(x, q) = 1 - (x . q) / (||x||_2 * ||q||_2)
    # For L2-normalized vectors: d(x, q) = 1 - x . q
    return np.maximum(0, 1.0 - vectors @ query).astype(np.float32)


def output_distances(raw: np.ndarray, metric: str) -> np.ndarray:
    """Convert internal distance values into their original distance scale.

    Input: raw (array of computed distances), metric (distance metric).
    Output: Array of Euclidean or cosine distances in float32 format.
    """
    if metric == "euclidean":
        # Euclidean distance: d(x, q) = sqrt(d^2(x, q))
        return np.sqrt(np.maximum(raw, 0)).astype(np.float32)
    return raw.astype(np.float32)


def nearest(raw_distances: np.ndarray, ids: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Select the k nearest neighbours based on their distances.

    Input: raw_distances (array of distances), ids (corresponding vector IDs), k (number of
        neighbours).
    Output: IDs and distances of the k nearest neighbours, or all available neighbours if fewer than
        k exist.
    """
    order = np.lexsort((ids, raw_distances))[:k]
    # Sort candidates by ascending distance.
    # Use vector IDs to break ties and ensure deterministic ordering.
    return ids[order], raw_distances[order]
