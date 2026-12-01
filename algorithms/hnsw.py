"""Hierarchical Navigable Small World (HNSW) graph-based nearest-neighbour search."""

from __future__ import annotations
import heapq
import math
import sys
from collections.abc import Sequence
import numpy as np
from .common import prepare_vectors, output_distances
from .base import ANNIndex


class HNSWIndex(ANNIndex):
    """Hierarchical Navigable Small World graph (Malkov and Yashunin, 2020).

    Layer 0 holds every vector and each higher layer a random, sparser subset.
    A query descends greedily from the top layer, then runs an ef_search-wide
    best-first search on layer 0.
    """

    def __init__(
        self,
        metric: str = "euclidean",
        M: int = 8,
        ef_construction: int = 40,
        ef_search: int = 40,
        seed: int = 42,
        max_layers: int = 32,
    ):
        """Initialize the hierarchical graph configuration.

        Input: metric, M (initial neighbour limit), ef_construction (build search width), ef_search
            (query search width), seed, max_layers.
        Output: Initialized HNSWIndex object.
        """
        if metric not in {"euclidean", "cosine"}:
            raise ValueError("Invalid metric")
        if M < 2 or ef_construction < M or ef_search < 1 or max_layers < 1:
            raise ValueError("M>=2, ef_construction>=M, ef_search>=1, max_layers>=1 required")
        # Store parameters and initialize graph layers, entry point and diagnostics.
        self.metric = metric
        self.M, self.ef_construction, self.ef_search = M, ef_construction, ef_search
        self.seed, self.max_layers = seed, max_layers
        self.vectors = None
        self.layers: list[dict[int, list[int]]] = []
        self.levels: list[int] = []
        self.entry_point: int | None = None
        self.max_level = -1
        self._rng = np.random.default_rng(seed)
        self.last_fallback_flags: list[bool] = []

    def _random_level(self) -> int:
        """Sample the highest layer assigned to a new vertex.

        Input: Random generator, M and max_layers.
        Output: Integer layer index between 0 and max_layers - 1.
        """
        # Sample U ~ Uniform(0, 1); clip away from zero to avoid log(0).
        u = max(float(self._rng.random()), np.finfo(float).tiny)
        # Level: l = min(max_layers - 1, floor(-ln(U) / ln(M))).
        # Before truncation, P(l >= j) = M^(-j), giving fewer nodes in higher layers.
        return min(self.max_layers - 1, int(-math.log(u) / math.log(self.M)))

    def _distance(self, q: np.ndarray, node: int) -> float:
        """Calculate the internal distance between a query and a graph vertex.

        Input: q (query vector), node (database vector ID).
        Output: Squared Euclidean or cosine distance.
        """
        if self.metric == "euclidean":
            # Difference vector: delta = x_node - q.
            delta = self.vectors[node] - q
            # Squared Euclidean distance: d^2(x, q) = delta dot delta.
            return float(delta @ delta)
        # Cosine distance for normalized vectors: d_cos(x, q) = max(0, 1 - x dot q).
        return float(max(0.0, 1.0 - self.vectors[node] @ q))

    def _search_layer(
        self, q: np.ndarray, entry_points: Sequence[int], ef: int, layer: int
    ) -> list[tuple[float, int]]:
        """Perform bounded best-first search within one graph layer.

        Input: q (query), entry_points (starting IDs), ef (result-heap capacity), layer.
        Output: Sorted list of up to ef (distance, node ID) pairs.
        """
        # Initialize the adjacency reference, visited set and two priority queues.
        # The candidate min-heap expands closest nodes; the best max-heap retains results.
        adjacency = self.layers[layer]
        visited: set[int] = set()
        candidates: list[tuple[float, int]] = []
        best: list[tuple[float, int]] = []  # max-heap of (-distance, -node)
        # Seed both heaps using valid, unique entry points.
        for node in entry_points:
            if node not in adjacency or node in visited:
                continue
            visited.add(node)
            d = self._distance(q, node)
            heapq.heappush(candidates, (d, node))
            heapq.heappush(best, (-d, -node))
            if len(best) > ef:
                heapq.heappop(best)
        # Expand the closest pending candidate and inspect unvisited neighbours.
        # Input: Candidate heap, best heap and layer adjacency.
        # Output: Updated best heap with up to ef closest discovered vertices.
        while candidates:
            d, node = heapq.heappop(candidates)
            # Stop when the best heap is full and the closest pending distance
            # exceeds the largest retained distance: d_pending > d_worst.
            if len(best) >= ef and d > -best[0][0]:
                break
            for other in adjacency[node]:
                if other in visited:
                    continue
                visited.add(other)
                # Compute the distance from the query to a newly visited neighbour.
                nd = self._distance(q, other)
                # Use vector ID to break equal-distance ties consistently.
                # Retain a neighbour if space remains or its (distance, ID) improves the heap.
                if len(best) < ef or (nd, other) < (-best[0][0], -best[0][1]):
                    heapq.heappush(candidates, (nd, other))
                    heapq.heappush(best, (-nd, -other))
                    if len(best) > ef:
                        heapq.heappop(best)
        # Restore positive distances and IDs, then sort by distance and ID.
        return sorted((-d, -node) for d, node in best)

    def _select_neighbors(
        self,
        q: np.ndarray,
        candidates: list[tuple[float, int]],
        limit: int,
        *,
        exclude: int | None = None,
    ) -> list[int]:
        """Select nearby but diverse graph neighbours.

        Input: q (reference vector; distances supplied in candidates), candidates (distance, node ID
            pairs), limit, exclude (optional excluded node ID).
        Output: List of up to limit selected neighbour IDs.
        """
        taken: list[int] = []
        rejected: list[int] = []
        seen = set()
        # Consider candidates in increasing distance order and skip duplicates/self-links.
        for dist, node in sorted(candidates):
            if node == exclude or node in seen:
                continue
            seen.add(node)
            # Diversity rule: accept candidate v if d(v, u) > d(q, v)
            # for every already selected neighbour u (using the internal distance metric).
            if all(self._distance(self.vectors[node], picked) > dist for picked in taken):
                taken.append(node)
            else:
                rejected.append(node)
            if len(taken) == limit:
                break
        # Fill unused neighbour slots with previously rejected candidates, in order.
        if len(taken) < limit:
            taken.extend(rejected[: limit - len(taken)])
        return taken

    def _connect(self, node: int, neighbors: list[int], layer: int):
        """Connect a new node and prune reverse links when necessary.

        Input: node (new vertex ID), neighbors (selected IDs), layer.
        Output: Updated adjacency lists in the specified layer (returns None).
        """
        # Degree limit for existing neighbours: M_max = 2M at layer 0, M otherwise.
        degree_limit = self.M * 2 if layer == 0 else self.M
        adj = self.layers[layer]
        adj[node] = list(neighbors)
        # Store outgoing links from the new node and add reverse links.
        for other in neighbors:
            if node not in adj[other]:
                adj[other].append(node)
            # Prune the existing node if its neighbour count exceeds the degree limit.
            if len(adj[other]) > degree_limit:
                q = self.vectors[other]
                options = [
                    (self._distance(q, candidate), candidate)
                    for candidate in adj[other]
                    if candidate != other
                ]
                # Pruning can produce directed edges; do not remove reverse
                # links unnecessarily, as that can reduce reachability.
                adj[other] = self._select_neighbors(q, options, degree_limit, exclude=other)

    def fit(self, vectors: np.ndarray) -> "HNSWIndex":
        """Build the hierarchical proximity graph by sequential vertex insertion.

        Input: vectors (n x d database matrix).
        Output: Fitted HNSWIndex object with graph layers and entry point.
        """
        # Validate vectors and reset graph state for reproducible construction.
        self.vectors = prepare_vectors(vectors, self.metric)
        self.layers = []
        self.levels = []
        self.entry_point = None
        self.max_level = -1
        self._rng = np.random.default_rng(self.seed)
        self.last_fallback_flags = []
        # Insert each database vector into its sampled layers.
        # Input: New vertex and existing graph.
        # Output: Updated layer adjacency lists and entry point.
        for node, q in enumerate(self.vectors):
            level = self._random_level()
            self.levels.append(level)
            # Create missing layers and register the vertex at levels 0 through level.
            while len(self.layers) <= level:
                self.layers.append({})
            for layer in range(level + 1):
                self.layers[layer][node] = []
            # Use the first inserted vertex as the initial entry point.
            if self.entry_point is None:
                self.entry_point = node
                self.max_level = level
                continue
            previous_top = self.max_level
            entry = [self.entry_point]
            # Start at the sparse layers, greedily finding a better entry point.
            for layer in range(previous_top, level, -1):
                best = self._search_layer(q, entry, 1, layer)
                entry = [best[0][1]]

            # Search and connect in all shared layers, from the highest to the base layer.
            for layer in range(min(level, previous_top), -1, -1):
                candidates = self._search_layer(q, entry, self.ef_construction, layer)
                # Select M initial neighbours at every layer. Existing nodes
                # may grow to 2M at layer zero through reverse-edge insertion.
                picked = self._select_neighbors(q, candidates, self.M, exclude=node)
                self._connect(node, picked, layer)
                # Carry candidate entry points to the next lower (denser) layer.
                entry = [v for _, v in candidates]

            # Replace the global entry point if the new vertex has a higher level.
            if level > previous_top:
                self.entry_point = node
                self.max_level = level
        return self

    def graph_reachability(self) -> float:
        """Measure base-layer reachability for graph diagnostics.

        Input: Fitted graph and entry point.
        Output: Fraction of base-layer vertices reachable via directed edges.
        """
        if self.vectors is None or self.entry_point is None:
            raise RuntimeError("Call fit() first")
        adjacency = self.layers[0]
        visited = {self.entry_point}
        pending = [self.entry_point]
        # Perform depth-first traversal without a search-width limit.
        while pending:
            node = pending.pop()
            for other in adjacency[node]:
                if other not in visited:
                    visited.add(other)
                    pending.append(other)
        # Reachability = number of reachable vertices / number of base-layer vertices.
        return len(visited) / len(adjacency)

    @property
    def last_fallback_rate(self) -> float:
        """Summarize fallback usage for the latest query batch.

        Input: Stored Boolean fallback flags.
        Output: Fraction of queries using fallback; zero if no flags are recorded.
        """
        # Fraction of queries in the most recent query() call using fallback.
        # Fallback rate = number of fallback queries / total queries.
        return (
            sum(self.last_fallback_flags) / len(self.last_fallback_flags)
            if self.last_fallback_flags
            else 0.0
        )

    @property
    def index_bytes(self) -> int:
        """Estimate memory occupied by vectors and graph structures.

        Input: Stored vectors and all graph layers.
        Output: Approximate index memory in bytes; zero before fitting.
        """
        if self.vectors is None:
            return 0
        # Edge count E = sum of outgoing degrees across all layers.
        edge_count = sum(len(neighbors) for layer in self.layers for neighbors in layer.values())
        # Layer node count V = sum of vertex counts across all layers (with repeats).
        node_count = sum(len(layer) for layer in self.layers)
        # Rough Python structure estimate; inspect process RSS for actual heap use.
        # Estimated memory = vector bytes + E*(8 + Python integer size) + 96*V.
        return int(self.vectors.nbytes + edge_count * (8 + sys.getsizeof(0)) + node_count * 96)

    def query(self, queries: np.ndarray, k: int = 10):
        """Retrieve approximate nearest neighbours through hierarchical graph search.

        Input: queries (m x d matrix or single vector), k (neighbour count).
        Output: Two (m, k) arrays of neighbour IDs and distances.
        """
        if self.vectors is None:
            raise RuntimeError("Call fit() first")
        if not 1 <= k <= len(self.vectors):
            raise ValueError("k out of range")
        # Validate and preprocess queries using the database metric.
        queries = prepare_vectors(queries, self.metric)
        if queries.shape[1] != self.vectors.shape[1]:
            raise ValueError("Query dimensions differ")
        results, distances = [], []
        fallback_flags = []
        # Search the graph independently for each query.
        # Input: Query q and graph entry point.
        # Output: k neighbour IDs, distances and a fallback flag.
        for q in queries:
            entry = [self.entry_point]
            # Greedily descend upper layers using ef = 1 to refine the entry point.
            for layer in range(self.max_level, 0, -1):
                closest = self._search_layer(q, entry, 1, layer)
                entry = [closest[0][1]]
            # Base-layer search width: ef = max(ef_search, k).
            candidates = self._search_layer(q, entry, max(self.ef_search, k), 0)
            # Trigger additional searches if fewer than k candidates are found.
            used_fallback = len(candidates) < k
            if used_fallback:
                # Small disconnected components can arise for pathological inputs;
                # seed additional searches without evaluating every database vector.
                known = {v for _, v in candidates}
                for extra in range(len(self.vectors)):
                    if extra in known:
                        continue
                    more = self._search_layer(q, [extra], max(self.ef_search, k), 0)
                    for item in more:
                        if item[1] not in known:
                            candidates.append(item)
                            known.add(item[1])
                    if len(candidates) >= k:
                        break
            # Sort discovered candidates and retain the k closest.
            selected = sorted(candidates)[:k]
            ids = np.asarray([node for _, node in selected], dtype=np.int64)
            raw_dist = np.asarray([dist for dist, _ in selected], dtype=np.float32)
            results.append(ids)
            distances.append(output_distances(raw_dist, self.metric))
            fallback_flags.append(used_fallback)
        # Save fallback diagnostics and return the stacked query results.
        self.last_fallback_flags = fallback_flags
        return np.stack(results), np.stack(distances)
