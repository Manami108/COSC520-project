"""Inverted File Index (IVF) with k-means-style clustering and candidate reranking."""

from __future__ import annotations
import numpy as np
from .common import prepare_vectors, distances_to_query, nearest, output_distances
from .base import ANNIndex


class IVFIndex(ANNIndex):
    """Inverted file index: k-means partitioning with nprobe-cluster search.

    Each vector is stored in the inverted list of its nearest centroid; a query
    scans only the nprobe closest lists and re-ranks those vectors exactly.
    """

    def __init__(
        self,
        metric: str = "euclidean",
        n_clusters: int = 64,
        nprobe: int = 4,
        train_size: int = 10000,
        max_iter: int = 15,
        seed: int = 42,
    ):
        """Initialize IVF parameters and empty index structures.

        Input: metric, n_clusters (cluster count), nprobe (initial probe count), train_size (maximum
            training sample), max_iter, seed.
        Output: Initialized IVFIndex object.
        """
        if metric not in {"euclidean", "cosine"}:
            raise ValueError("Invalid metric")
        if n_clusters < 1 or nprobe < 1 or nprobe > n_clusters or train_size < n_clusters:
            raise ValueError("Invalid cluster, nprobe or train_size")
        if max_iter < 1:
            raise ValueError("max_iter must be positive")
        self.metric, self.n_clusters, self.nprobe = metric, n_clusters, nprobe
        self.train_size, self.max_iter, self.seed = train_size, max_iter, seed
        self.vectors = None
        self.centroids = None
        self.lists = None
        self.last_probe_counts = []
        self.last_candidate_counts = []

    def _assign(self, points: np.ndarray) -> np.ndarray:
        """Assign each vector to its closest centroid.

        Input: points (matrix of vectors) and stored centroids.
        Output: One int32 cluster ID per vector.
        """
        centroids = self.centroids
        if self.metric == "cosine":
            # For normalized vectors: cosine distance d(x, c) = 1 - x dot c.
            dis = 1.0 - points @ centroids.T
        else:
            # Squared norm: ||x||^2 = sum_i x_i^2.
            sq = np.sum(points * points, axis=1, keepdims=True)
            # Squared centroid norm: ||c||^2 = sum_i c_i^2.
            c_sq = np.sum(centroids * centroids, axis=1)[None, :]
            # Squared Euclidean distance: ||x - c||^2 = ||x||^2 + ||c||^2 - 2(x dot c).
            dis = sq + c_sq - 2.0 * points @ centroids.T
        return np.argmin(dis, axis=1).astype(np.int32)

    def fit(self, vectors: np.ndarray) -> "IVFIndex":
        """Train cluster centroids and construct inverted lists.

        Input: vectors (n x d database matrix).
        Output: Fitted IVFIndex object with centroids and inverted lists.
        """
        # Validate database vectors and normalize for cosine distance.
        self.vectors = prepare_vectors(vectors, self.metric)
        n, d = self.vectors.shape
        if self.n_clusters > n:
            raise ValueError("n_clusters exceeds number of vectors")
        rng = np.random.default_rng(self.seed)
        # Sample training vectors without replacement.
        train_ids = rng.choice(n, size=min(n, self.train_size), replace=False)
        train = self.vectors[train_ids]
        # Initialize centroids by randomly selecting distinct training vectors.
        self.centroids = train[rng.choice(len(train), self.n_clusters, replace=False)].copy()
        # Perform iterative clustering.
        # Input: Training sample and current centroids.
        # Output: Updated centroids after assignment and mean calculation.
        for _ in range(self.max_iter):
            counts = np.zeros(self.n_clusters, dtype=np.int64)
            sums = np.zeros((self.n_clusters, d), dtype=np.float64)
            # Assign training vectors in chunks to limit temporary memory.
            for start in range(0, len(train), 4096):
                pts = train[start : start + 4096]
                labels = self._assign(pts)
                # Cluster count: n_j = sum_i I(label(x_i) = j).
                np.add.at(counts, labels, 1)
                # Cluster sum: S_j = sum_{i: label(x_i) = j} x_i.
                np.add.at(sums, labels, pts)
            updated = self.centroids.copy()
            nonempty = counts > 0
            # Centroid update: c_j = S_j / n_j for each nonempty cluster.
            updated[nonempty] = (sums[nonempty] / counts[nonempty, None]).astype(np.float32)
            # Identify empty clusters and reinitialize them using training vectors.
            empty = np.flatnonzero(~nonempty)
            if len(empty):
                updated[empty] = train[rng.choice(len(train), len(empty), replace=True)]
            if self.metric == "cosine":
                # Cosine centroid normalization: c_j <- c_j / ||c_j||_2.
                updated = prepare_vectors(updated, "cosine")
            # Stop if every centroid coordinate changes by at most 1e-5.
            if np.allclose(updated, self.centroids, rtol=0, atol=1e-5):
                self.centroids = updated
                break
            self.centroids = updated
        # Build inverted lists using all database vectors.
        # Input: Database vectors and final centroids.
        # Output: List of vector IDs assigned to each cluster.
        inv_lists = [[] for _ in range(self.n_clusters)]
        for start in range(0, n, 8192):
            labels = self._assign(self.vectors[start : start + 8192])
            for offset, label in enumerate(labels):
                inv_lists[int(label)].append(start + offset)
        # Store each inverted list as an int64 array.
        self.lists = [np.asarray(bucket, dtype=np.int64) for bucket in inv_lists]
        self.last_probe_counts = []
        self.last_candidate_counts = []
        return self

    @property
    def index_bytes(self) -> int:
        """Report array-based index memory.

        Input: Stored database, centroid and inverted-list arrays.
        Output: Total array bytes; zero before fitting.
        """
        if self.vectors is None:
            return 0
        # Memory = database bytes + centroid bytes + sum of inverted-list bytes.
        return int(self.vectors.nbytes + self.centroids.nbytes + sum(x.nbytes for x in self.lists))

    def query(self, queries: np.ndarray, k: int = 10):
        """Search nearby clusters and rerank their vectors.

        Input: queries (m x d matrix or single vector), k (neighbour count).
        Output: Two (m, k) arrays of neighbour IDs and distances.
        """
        if self.vectors is None:
            raise RuntimeError("Call fit() first")
        if not 1 <= k <= len(self.vectors):
            raise ValueError("k out of range")
        # Validate and preprocess queries.
        queries = prepare_vectors(queries, self.metric)
        if queries.shape[1] != self.vectors.shape[1]:
            raise ValueError("Query dimensions differ")
        found, distances = [], []
        probe_counts, candidate_counts = [], []
        # Select clusters and search their members for each query.
        # Input: Query q, centroids and inverted lists.
        # Output: k nearest candidates and probe/candidate counts.
        for q in queries:
            # Compute the distances from q to all cluster centroids.
            cdist = distances_to_query(self.centroids, q, self.metric)
            # Order clusters by ascending centroid distance.
            centroid_order = np.argsort(cdist, kind="stable")
            selected = []
            count = 0
            # Collect members from at least nprobe nearest clusters and enough to return k.
            for j, center_id in enumerate(centroid_order):
                group = self.lists[int(center_id)]
                selected.append(group)
                # Candidate count: count = sum of selected cluster sizes.
                count += len(group)
                # Include more clusters if the nominal nprobe does not supply k vectors.
                if j + 1 >= self.nprobe and count >= k:
                    break
            # Candidate set: union of the inverted lists for the selected clusters.
            ids = np.concatenate(selected)
            # Compute exact distances to candidate vectors (see common.py).
            ds = distances_to_query(self.vectors[ids], q, self.metric)
            # Select the k closest candidates and convert distances for output.
            nearest_ids, nearest_ds = nearest(ds, ids, k)
            found.append(nearest_ids)
            distances.append(output_distances(nearest_ds, self.metric))
            probe_counts.append(len(selected))
            candidate_counts.append(count)
        # Save actual probe counts and candidate counts for the most recent batch.
        self.last_probe_counts = probe_counts
        self.last_candidate_counts = candidate_counts
        return np.stack(found), np.stack(distances)
