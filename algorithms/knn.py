"""Exact (brute-force) k-nearest-neighbour search, used as the ground-truth baseline."""

from __future__ import annotations
import numpy as np
from .common import prepare_vectors
from .base import ANNIndex


class BruteForceKNN(ANNIndex):
    """Exact nearest-neighbour search using chunked exhaustive distance computation."""

    def __init__(self, metric: str = "euclidean", chunk_size: int = 8192):
        """Initialize the exact-search configuration.

        Input: metric (euclidean or cosine), chunk_size (vectors per block).
        Output: Initialized BruteForceKNN object.
        """
        if metric not in {"euclidean", "cosine"}:
            raise ValueError("metric must be 'euclidean' or 'cosine'")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.metric = metric
        self.chunk_size = chunk_size
        self.vectors: np.ndarray | None = None

    def _prepare(self, values: np.ndarray) -> np.ndarray:
        """Validate and preprocess vectors; normalize for cosine distance.

        Input: values (one vector or a matrix of vectors).
        Output: Contiguous float32 matrix.
        """
        return prepare_vectors(values, self.metric)

    def fit(self, vectors: np.ndarray) -> "BruteForceKNN":
        """Store all database vectors without building an auxiliary index.

        Input: vectors (n x d database matrix).
        Output: Fitted BruteForceKNN object.
        """
        self.vectors = self._prepare(vectors)
        return self

    @property
    def index_bytes(self) -> int:
        """Report the memory occupied by the stored vector array.

        Input: Stored vectors (if fitted).
        Output: Number of bytes; zero before fitting.
        """
        return 0 if self.vectors is None else self.vectors.nbytes

    def query(self, queries: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Find the exact k nearest neighbours for each query.

        Input: queries (m x d matrix or single vector), k (neighbour count).
        Output: Two (m, k) arrays of neighbour IDs and distances.
        """
        if self.vectors is None:
            raise RuntimeError("Call fit() before query()")
        if not 1 <= k <= len(self.vectors):
            raise ValueError("k must be between 1 and the database size")
        # Preprocess queries using the same metric as the database.
        queries = self._prepare(queries)
        if queries.shape[1] != self.vectors.shape[1]:
            raise ValueError("Query dimensions do not match the database")
        # Allocate result arrays for all queries.
        indices = np.empty((len(queries), k), dtype=np.int64)
        distances = np.empty((len(queries), k), dtype=np.float32)
        # Process one query at a time.
        # Input: Query q and the stored database.
        # Output: Its k globally closest vector IDs and squared distances.
        for qi, q in enumerate(queries):
            best_indices = np.empty(0, dtype=np.int64)
            best_sq_dists = np.empty(0, dtype=np.float32)
            # Scan all database vectors in chunks to limit temporary memory.
            # Input: Database chunk and query q.
            # Output: Local candidates merged into the running top-k.
            for start in range(0, len(self.vectors), self.chunk_size):
                block = self.vectors[start : start + self.chunk_size]
                # Formula: delta = x - q for each database vector x.
                difference = block - q
                # Squared Euclidean distance: d^2(x, q) = sum_i (x_i - q_i)^2.
                # This also preserves cosine ranking for unit-normalized vectors.
                sq_dists = np.einsum("ij,ij->i", difference, difference)
                # Select at most k nearest candidates from the current chunk.
                take = min(k, len(block))
                if take == len(block):
                    local = np.arange(len(block), dtype=np.int64)
                else:
                    # Partition is fast, but its choice among boundary ties is
                    # unspecified. Keep all strictly closer points and fill
                    # the remaining places with the smallest tied vector IDs.
                    local = np.argpartition(sq_dists, take - 1)[:take]
                    # Find the largest distance in the provisional top-k (tie threshold).
                    cutoff = np.max(sq_dists[local])
                    closer = local[sq_dists[local] < cutoff]
                    tied = np.flatnonzero(sq_dists == cutoff)
                    local = np.concatenate((closer, tied[: take - len(closer)]))
                # Merge local and previous top-k candidates using global vector IDs.
                candidate_indices = np.concatenate((best_indices, local + start))
                candidate_sq_dists = np.concatenate((best_sq_dists, sq_dists[local]))
                # At most 2k candidates: sort by distance, then global ID,
                # before truncating, so ties across chunks are deterministic.
                ordered = np.lexsort((candidate_indices, candidate_sq_dists))[:k]
                best_indices = candidate_indices[ordered]
                best_sq_dists = candidate_sq_dists[ordered]
            # Store the final neighbour IDs and convert distances to the requested metric.
            indices[qi] = best_indices
            if self.metric == "euclidean":
                # Euclidean distance: d(x, q) = sqrt(d^2(x, q)).
                distances[qi] = np.sqrt(np.maximum(best_sq_dists, 0))
            else:
                # For unit vectors: ||x - q||^2 = 2 - 2(x dot q).
                # Cosine distance: d_cos(x, q) = ||x - q||^2 / 2.
                distances[qi] = np.maximum(best_sq_dists / 2, 0)
        return indices, distances
