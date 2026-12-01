"""Vamana single-layer proximity graph with greedy search and robust pruning."""

from __future__ import annotations
import heapq
import sys
import numpy as np
from .common import prepare_vectors, distances_to_query, output_distances
from .base import ANNIndex


class VamanaIndex(ANNIndex):
    """Vamana single-layer proximity graph (Subramanya et al., 2019).

    The graph has at most R out-edges per vertex, pruned with RobustPrune(alpha);
    queries run GreedySearch with a candidate list of size search_L.
    """

    def __init__(
        self,
        metric: str = "euclidean",
        R: int = 16,
        L: int = 40,
        alpha: float = 1.2,
        search_L: int = 40,
        passes: int = 2,
        seed: int = 42,
    ):
        """Initialize Vamana graph parameters.

        Input: metric, R (maximum out-degree), L (construction search width), alpha (pruning
            factor), search_L (query search width), passes, seed.
        Output: Initialized VamanaIndex object.
        """
        if metric not in {"euclidean", "cosine"}:
            raise ValueError("Unsupported metric")
        if R < 1 or L < R or search_L < 1 or alpha < 1 or passes < 1:
            raise ValueError("Require R>=1, L>=R, search_L>=1, alpha>=1, passes>=1")
        # Store configuration and initialize graph structures.
        self.metric, self.R, self.L, self.alpha = metric, R, L, float(alpha)
        self.search_L, self.passes, self.seed = search_L, passes, seed
        self.vectors = None
        self.graph: list[list[int]] = []
        self.entry_point: int | None = None

    def _distance(self, q: np.ndarray, ids: list[int] | np.ndarray) -> np.ndarray:
        """Compute distances from a query to selected database vectors.

        Input: q (query vector), ids (database vector IDs).
        Output: Array of squared Euclidean or cosine distances (see common.py).
        """
        return distances_to_query(self.vectors[ids], q, self.metric)

    def _greedy_search(
        self,
        q: np.ndarray,
        entry: int,
        width: int,
        *,
        exclude: int | None = None,
        expanded: list[int] | None = None,
    ) -> list[tuple[float, int]]:
        """Perform bounded best-first search over the graph.

        Input: q (query), entry (starting vertex), width (result-heap capacity), exclude (optional
            excluded ID), expanded (optional list to record expansions).
        Output: Sorted (distance, vertex ID) pairs, excluding the specified vertex; expanded is
            updated in place when supplied.
        """
        # Initialize visited vertices and heaps using the entry vertex.
        # The frontier expands closest vertices; the best heap retains close candidates.
        seen = {entry}
        initial = float(self._distance(q, [entry])[0])
        frontier = [(initial, entry)]
        best = [(-initial, -entry)]
        # Explore the closest pending vertex and evaluate unvisited neighbours.
        # Input: Frontier heap, best heap and graph adjacency.
        # Output: Updated best heap with at most width candidates.
        while frontier:
            dist, vertex = heapq.heappop(frontier)
            # Stop if the best heap is full and the closest pending (distance, ID)
            # is worse than the largest retained (distance, ID).
            if len(best) >= width and (dist, vertex) > (-best[0][0], -best[0][1]):
                break
            # Record expanded vertices for construction, except the excluded vertex.
            if expanded is not None and vertex != exclude:
                expanded.append(vertex)
            unseen = [v for v in self.graph[vertex] if v not in seen]
            if not unseen:
                continue
            seen.update(unseen)
            # Compute query distances for all newly discovered neighbours.
            scores = self._distance(q, unseen)
            for v, d in zip(unseen, scores):
                d = float(d)
                # Retain a candidate if space remains or its (distance, ID) improves the heap.
                if len(best) < width or (d, v) < (-best[0][0], -best[0][1]):
                    heapq.heappush(frontier, (d, v))
                    heapq.heappush(best, (-d, -v))
                    if len(best) > width:
                        heapq.heappop(best)
        # Restore positive distances and IDs; omit the excluded vertex and sort.
        return sorted((-d, -v) for d, v in best if -v != exclude)

    def _robust_prune(self, vertex: int, candidates: list[int], alpha: float) -> list[int]:
        """Select nearby and diverse outgoing edges using RobustPrune.

        Input: vertex (reference vertex ID), candidates (potential neighbours), alpha.
        Output: List of at most R selected outgoing neighbour IDs.
        """
        # Remove duplicate candidates and the reference vertex itself.
        ids = np.asarray(sorted(set(candidates) - {vertex}), dtype=np.int64)
        if not len(ids):
            return []
        # Compute distances d(v, u) from reference vertex v to each candidate u.
        dv = self._distance(self.vectors[vertex], ids).astype(np.float64)
        # Euclidean distances are squared internally, so square alpha as well.
        # For squared Euclidean distances, alpha*d(p,u) <= d(v,u) is equivalent
        # to alpha^2*d^2(p,u) <= d^2(v,u); otherwise use alpha directly.
        factor = alpha**2 if self.metric == "euclidean" else alpha
        remaining = np.ones(len(ids), dtype=bool)
        chosen = []
        # Repeat neighbour selection until no candidates remain or R is reached.
        while remaining.any() and len(chosen) < self.R:
            selectable = np.flatnonzero(remaining)
            # Choose p = argmin_u d(v, u) among remaining candidates; break ties by ID.
            selected = min(selectable, key=lambda j: (dv[j], int(ids[j])))
            p = int(ids[selected])
            chosen.append(p)
            remaining[selected] = False
            other = np.flatnonzero(remaining)
            if len(other):
                # Compute distances from the newly selected neighbour p to remaining candidates.
                pd = self._distance(self.vectors[p], ids[other])
                # Prune candidate u if alpha*d(p, u) <= d(v, u).
                # For squared Euclidean distances, apply alpha^2*d^2(p, u) <= d^2(v, u).
                remaining[other[pd * factor <= dv[other]]] = False
        return chosen

    def fit(self, vectors: np.ndarray) -> "VamanaIndex":
        """Construct and refine the Vamana proximity graph.

        Input: vectors (n x d database matrix).
        Output: Fitted VamanaIndex object with graph and entry point.
        """
        # Validate and preprocess database vectors.
        self.vectors = prepare_vectors(vectors, self.metric)
        n = len(self.vectors)
        # Handle the single-vector case without creating graph edges.
        if n < 2:
            self.graph = [[] for _ in range(n)]
            self.entry_point = 0
            return self
        rng = np.random.default_rng(self.seed)
        # Initial out-degree: R_initial = min(R, n - 1).
        initial_degree = min(self.R, n - 1)
        self.graph = []
        # Initialize a random directed graph with no self-links.
        # Input: n vertices, initial_degree and random generator.
        # Output: Random outgoing neighbour list for every vertex.
        for i in range(n):
            # Sample without replacement from [0, n) excluding i.
            picks = rng.choice(n - 1, size=initial_degree, replace=False)
            # Map sampled IDs j to j + I(j >= i) to skip vertex i.
            picks = picks + (picks >= i)
            self.graph.append([int(v) for v in picks])
        # Approximate medoid sampled deterministically, avoids O(n^2) full medoid.
        # Select an approximate central entry point using up to 256 sampled vectors.
        sample_ids = rng.choice(n, size=min(n, 256), replace=False)
        # Sample centroid: c = (1 / |S|) * sum_{i in S} x_i.
        centroid = self.vectors[sample_ids].mean(axis=0)
        if self.metric == "cosine":
            # L2 norm: ||c||_2 = sqrt(sum_j c_j^2).
            norm = np.linalg.norm(centroid)
            # Normalize centroid: c <- c / ||c||_2; use a stored unit vector if norm is zero.
            centroid = centroid / norm if norm > 0 else self.vectors[0]
        # Entry vertex: s = argmin_{i in S} d(c, x_i).
        # This is a sampled centroid-nearest vertex, not an exact full-data medoid.
        self.entry_point = int(sample_ids[np.argmin(self._distance(centroid, sample_ids))])

        # Refine the graph over multiple construction passes.
        # Input: Initial graph and construction parameters.
        # Output: Updated graph with pruned outgoing edges.
        for iteration in range(self.passes):
            # Original Vamana commonly uses alpha=1 in the first pass.
            # Pruning schedule: alpha_pass = 1 for the first of multiple passes,
            # and alpha for all remaining passes (or the only pass).
            pruning_alpha = 1.0 if iteration == 0 and self.passes > 1 else self.alpha
            # Visit every vertex in a reproducible random order.
            for v in rng.permutation(n):
                v = int(v)
                # RobustPrune uses the expanded vertices, not just the final list.
                expanded: list[int] = []
                self._greedy_search(
                    self.vectors[v], self.entry_point, min(self.L, n), exclude=v, expanded=expanded
                )
                # Combine current neighbours with the vertices expanded during greedy search.
                merged = self.graph[v] + expanded
                # Select at most R outgoing neighbours from the merged candidates.
                self.graph[v] = self._robust_prune(v, merged, pruning_alpha)
                # Insert reverse edges and re-prune any adjacency list exceeding R.
                for other in self.graph[v]:
                    if v not in self.graph[other]:
                        self.graph[other].append(v)
                    if len(self.graph[other]) > self.R:
                        self.graph[other] = self._robust_prune(
                            other, self.graph[other], pruning_alpha
                        )
        return self

    @property
    def index_bytes(self) -> int:
        """Estimate vector and adjacency-list memory.

        Input: Stored vectors and graph adjacency lists.
        Output: Estimated index memory in bytes; zero before fitting.
        """
        if self.vectors is None:
            return 0
        # Estimate; excludes allocations and some Python object overhead.
        # Memory estimate = vector bytes + sum(list size + sum(neighbour ID sizes)).
        return int(
            self.vectors.nbytes
            + sum(sys.getsizeof(a) + sum(sys.getsizeof(v) for v in a) for a in self.graph)
        )

    def query(self, queries: np.ndarray, k: int = 10):
        """Retrieve approximate nearest neighbours using greedy graph search.

        Input: queries (m x d matrix or single vector), k (neighbour count).
        Output: Two (m, k) arrays of neighbour IDs and distances.
        """
        if self.vectors is None:
            raise RuntimeError("Call fit() first")
        if not 1 <= k <= len(self.vectors):
            raise ValueError("k out of range")
        # Validate and preprocess queries with the database metric.
        queries = prepare_vectors(queries, self.metric)
        if queries.shape[1] != self.vectors.shape[1]:
            raise ValueError("Query dimensions differ")
        neighbors, distances = [], []
        # Search independently for each query.
        # Input: Query q, fitted graph and entry vertex.
        # Output: k nearest discovered neighbour IDs and converted distances.
        for q in queries:
            # Query search width: L_query = max(k, search_L).
            found = self._greedy_search(q, self.entry_point, max(k, self.search_L))
            # Sparse or disconnected graphs can produce fewer than k candidates.
            # Evaluate additional unseen database IDs until at least k results exist.
            # This fallback does not perform exhaustive exact search.
            if len(found) < k:
                known = {v for _, v in found}
                for v in range(len(self.vectors)):
                    if v not in known:
                        found.append((float(self._distance(q, [v])[0]), v))
                    if len(found) >= k:
                        break
            # Sort discovered candidates by distance and ID, then retain the first k.
            selected = sorted(found)[:k]
            neighbors.append([v for _, v in selected])
            distances.append(
                output_distances(
                    np.asarray([d for d, _ in selected], dtype=np.float32), self.metric
                )
            )
        # Return the stacked neighbour ID and distance arrays.
        return np.asarray(neighbors, dtype=np.int64), np.asarray(distances, dtype=np.float32)
