"""Locality-sensitive hashing using scaled Gaussian projections and hash buckets."""

from __future__ import annotations
from collections import defaultdict
import sys
import numpy as np
from .common import prepare_vectors, distances_to_query, nearest, output_distances
from .base import ANNIndex


class LSHIndex(ANNIndex):
    """Locality-sensitive hashing index (Datar et al., 2004).

    Builds L hash tables, each keyed by h concatenated Gaussian p-stable hashes, and
    re-ranks the vectors found in the query's buckets with exact distances.
    """

    def __init__(
        self,
        metric="cosine",
        n_tables=8,
        n_hashes=4,
        bucket_width=1.0,
        fallback_candidates=64,
        seed=42,
    ):
        """Initialize LSH parameters and empty index structures.

        Input: metric, n_tables (table count), n_hashes (projections per table), bucket_width,
            fallback_candidates (target minimum candidates), seed.
        Output: Initialized LSHIndex object.
        """
        if metric not in ("cosine", "euclidean"):
            raise ValueError("metric must be 'cosine' or 'euclidean'")
        if n_tables < 1 or not 1 <= n_hashes <= 63 or bucket_width <= 0 or fallback_candidates < 0:
            raise ValueError("Invalid LSH parameter")
        # Store the configuration and initialize index and diagnostic fields.
        self.metric = metric
        self.n_tables = n_tables
        self.n_hashes = n_hashes
        self.bucket_width = bucket_width
        self.fallback_candidates = fallback_candidates
        self.seed = seed
        self.vectors = None
        self._projections = None
        self._scales = None
        self._offsets = None
        self._tables = []
        self._fallback_ids = None
        self.last_candidate_counts = []
        self.last_fallback_flags = []

    def _hash_rows(self, rows, table_id):
        """Generate a compound hash key for each row in one table.

        Input: rows (matrix of vectors), table_id (hash table index).
        Output: List of tuples of integer hash codes.
        """
        # Random projection: p_j(x) = a_j dot x.
        projection = rows @ self._projections[table_id].T
        # Scaled projection: z_j(x) = p_j(x) / s_j, where s_j is the stored scale.
        normalized = projection / self._scales[table_id]
        # Hash formula: h_j(x) = floor((z_j(x) + b_j) / w),
        # where b_j is the random offset and w is the bucket width.
        codes = np.floor((normalized + self._offsets[table_id]) / self.bucket_width)
        # Compound key: g(x) = (h_1(x), ..., h_H(x)), where H = n_hashes.
        return [tuple(int(v) for v in row) for row in codes]

    def fit(self, vectors):
        """Build all LSH tables and prepare fallback candidates.

        Input: vectors (n x d database matrix).
        Output: Fitted LSHIndex object with hash tables and projection parameters.
        """
        # Validate vectors and L2-normalize when using cosine distance.
        self.vectors = prepare_vectors(vectors, self.metric)
        n, d = self.vectors.shape

        # Distinct, deterministic RNG streams for shared scale sample,
        # per-table projections/offsets, and shared fallback IDs. The table
        # RNG depends on its index, *not* the total number of tables.
        sample_rng = np.random.default_rng(np.random.SeedSequence([self.seed, 0]))
        # Select up to 2,048 vectors to estimate projection scales.
        sample_ids = sample_rng.choice(n, size=min(n, 2048), replace=False)
        sample = self.vectors[sample_ids]

        # Allocate projection, scale and offset arrays for every hash table.
        self._projections = np.empty((self.n_tables, self.n_hashes, d), dtype=np.float32)
        self._scales = np.empty((self.n_tables, self.n_hashes), dtype=np.float32)
        self._offsets = np.empty((self.n_tables, self.n_hashes), dtype=np.float32)
        self._tables = []

        # Construct each hash table independently.
        # Input: Prepared vectors, sample, and table-specific random seed.
        # Output: Mapping from compound hash keys to database vector IDs.
        for t in range(self.n_tables):
            rng_table = np.random.default_rng(np.random.SeedSequence([self.seed, 1, t]))
            # Gaussian projection: a_j ~ N(0, I_d).
            projection = rng_table.normal(size=(self.n_hashes, d)).astype(np.float32)
            self._projections[t] = projection
            # Scale: s_j = max(std(a_j dot x over sampled vectors), 1e-6).
            # The positive floor prevents division by zero.
            self._scales[t] = np.maximum(np.std(sample @ projection.T, axis=0), 1e-6)
            # Random offset: b_j ~ Uniform(0, w).
            self._offsets[t] = rng_table.uniform(0, self.bucket_width, size=self.n_hashes).astype(
                np.float32
            )

            # Hash database vectors in chunks and group IDs with matching keys.
            buckets = defaultdict(list)
            for start in range(0, n, 4096):
                for j, key in enumerate(
                    self._hash_rows(self.vectors[start : start + 4096], t), start
                ):
                    buckets[key].append(j)
            self._tables.append(dict(buckets))
        # Sample reproducible fallback IDs independently of the hash tables.
        fallback_rng = np.random.default_rng(np.random.SeedSequence([self.seed, 2]))
        # Fallback sample size: min(n, max(fallback_candidates, 1)).
        count = min(n, max(self.fallback_candidates, 1))
        self._fallback_ids = fallback_rng.choice(n, size=count, replace=False).astype(np.int64)
        self.last_candidate_counts = []
        self.last_fallback_flags = []
        return self

    @property
    def index_bytes(self):
        """Estimate index memory (not measured process memory).

        Input: Stored vectors, projection parameters and hash tables.
        Output: Estimated memory in bytes; zero before fitting.
        """
        if self.vectors is None:
            return 0
        # Estimated entry bytes = n_tables * n * (8 + Python integer size).
        estimated_table_entries = self.n_tables * len(self.vectors) * (8 + sys.getsizeof(0))
        # Estimated key bytes = 72 * total number of distinct table keys.
        estimated_keys = sum(len(t) * 72 for t in self._tables)
        # Total estimate = array bytes + estimated entry bytes + estimated key bytes.
        return int(
            self.vectors.nbytes
            + self._projections.nbytes
            + self._scales.nbytes
            + self._offsets.nbytes
            + estimated_table_entries
            + estimated_keys
        )

    def query(self, queries, k=10):
        """Retrieve approximate nearest neighbours from matching hash buckets.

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
        found, distances = [], []
        candidate_counts, fallback_flags = [], []
        # Retrieve and rerank candidates for each query.
        # Input: Query q and constructed hash tables.
        # Output: k nearest candidates and query diagnostics.
        for q in queries:
            # Candidate set: C(q) = union of all matching buckets across tables.
            candidates = set()
            for t, table in enumerate(self._tables):
                key = self._hash_rows(q[None], t)[0]
                candidates.update(table.get(key, ()))
            # Use fallback when |C(q)| < max(k, fallback_candidates).
            used_fallback = len(candidates) < max(k, self.fallback_candidates)
            if used_fallback:
                candidates.update(self._fallback_ids.tolist())
            # Ensure at least k candidates by adding the first k database IDs if needed.
            if len(candidates) < k:
                candidates.update(range(min(k, len(self.vectors))))
            # Convert unique candidates to sorted IDs for deterministic processing.
            ids = np.fromiter(sorted(candidates), dtype=np.int64)
            # Compute exact distances only within the candidate set (see common.py).
            ds = distances_to_query(self.vectors[ids], q, self.metric)
            # Select the k closest candidates, breaking distance ties by vector ID.
            result_ids, result_dists = nearest(ds, ids, k)
            found.append(result_ids)
            distances.append(output_distances(result_dists, self.metric))
            candidate_counts.append(len(ids))
            fallback_flags.append(used_fallback)
        # Save candidate counts and fallback flags for the most recent query batch.
        self.last_candidate_counts = candidate_counts
        self.last_fallback_flags = fallback_flags
        return np.stack(found), np.stack(distances)
