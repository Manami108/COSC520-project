"""Shared retrieval metrics, query benchmarking, and exact ground-truth caching."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
from algorithms.knn import BruteForceKNN

# Invalidate cached ground truth from before deterministic top-k tie handling.
GROUND_TRUTH_VERSION = "2"


def recall_at_k(ground_truth: np.ndarray, predicted: np.ndarray, k: int = 10) -> float:
    """Calculate mean top-k retrieval recall across queries.

    Input: Ground-truth and predicted neighbour ID matrices, and k.
    Output: Mean Recall@k in [0, 1].
    """
    truth = np.asarray(ground_truth)
    pred = np.asarray(predicted)
    if truth.ndim != 2 or pred.ndim != 2 or truth.shape[0] != pred.shape[0] or not len(truth):
        raise ValueError("Both arrays must be nonempty 2D with the same number of queries")
    if not 1 <= k <= truth.shape[1] or pred.shape[1] < k:
        raise ValueError("k must fit both sets of neighbors")
    # Recall@k = (1 / Q) * sum_i(|G_i[:k] intersect P_i[:k]| / k).
    return float(np.mean([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(truth, pred)]))


def benchmark_queries(index, queries: np.ndarray, k: int, *, warmup: int = 5, repeats: int = 3):
    """Benchmark single-query retrieval with warmup and repeated timings.

    Input: Fitted index, query matrix, k, warmup count, and repetition count.
    Output: Neighbour IDs, distances, and timing/diagnostic metrics.
    """
    qarray = np.asarray(queries)
    if qarray.ndim != 2 or not len(qarray) or repeats < 1 or warmup < 0:
        raise ValueError("Need nonempty (Q,D) queries, nonnegative warmup and positive repeats")
    # Warm up the index before recording timed queries.
    for q in qarray[: min(warmup, len(qarray))]:
        index.query(q, k=k)
    per_query_ms = []
    neighbors, distances = [], []
    candidate_counts, fallback_flags = [], []
    ivf_probes, ivf_candidates = [], []
    # Measure each query independently and retain the first returned result.
    for q in qarray:
        durations = []
        for repetition in range(repeats):
            start = perf_counter()
            ids, ds = index.query(q, k=k)
            # Latency (ms) = (end time - start time) * 1000.
            durations.append((perf_counter() - start) * 1000)
            if repetition == 0:
                neighbors.append(ids[0])
                distances.append(ds[0])
                # Read diagnostics outside the timed call, once per query.
                # Graph indexes can expose fallback flags without candidate counts.
                flags = getattr(index, "last_fallback_flags", ())
                counts = getattr(index, "last_candidate_counts", ())
                probes = getattr(index, "last_probe_counts", ())
                if len(flags):
                    fallback_flags.append(bool(flags[0]))
                    if len(counts):
                        candidate_counts.append(counts[0])
                if len(probes):
                    ivf_probes.append(probes[0])
                    if len(counts):
                        ivf_candidates.append(counts[0])
        # Per-query latency t_i = median of its repeated measurements.
        per_query_ms.append(float(np.median(durations)))
    timings = np.asarray(per_query_ms, dtype=np.float64)
    # Mean latency = sum(t_i) / Q, where Q is the number of queries.
    mean = float(timings.mean())
    result = {
        "mean_latency_ms": mean,
        # Median latency = median(t_1, ..., t_Q).
        "median_latency_ms": float(np.median(timings)),
        # P95 = 95th percentile of per-query latencies.
        "p95_latency_ms": float(np.percentile(timings, 95)),
        # Sample SD = sqrt(sum((t_i - mean)^2) / (Q - 1)); 0 for Q = 1.
        "latency_std_ms": float(timings.std(ddof=1)) if len(timings) > 1 else 0.0,
        # Estimated sequential QPS = 1000 / mean latency (ms).
        "queries_per_second": float(1000.0 / mean) if mean > 0 else float("inf"),
    }
    if candidate_counts:
        # Mean candidates = sum(c_i) / number of recorded candidate counts.
        result["mean_candidates"] = float(np.mean(candidate_counts))
        # Candidate fraction = mean candidates / database size.
        result["candidate_fraction"] = float(np.mean(candidate_counts) / len(index.vectors))
    if fallback_flags:
        # Fallback rate = number of fallback queries / number of recorded flags.
        result["fallback_rate"] = float(np.mean(fallback_flags))
    if ivf_probes:
        # Mean probes = sum(probes_i) / number of recorded probe counts.
        result["mean_clusters_probed"] = float(np.mean(ivf_probes))
    if ivf_candidates:
        # Mean IVF candidates = sum(c_i) / number of recorded IVF counts.
        result["mean_ivf_candidates"] = float(np.mean(ivf_candidates))
    # One graph-level diagnostic after timing, not once per query.
    reachability = getattr(index, "graph_reachability", None)
    if callable(reachability):
        result["graph_reachability"] = float(reachability())
    return np.asarray(neighbors), np.asarray(distances), result


def _fingerprint(base: np.ndarray, queries: np.ndarray) -> str:
    """Identify the exact database and query arrays using a content hash.

    Input: Base and query arrays.
    Output: First 16 hexadecimal characters of the SHA-256 digest.
    """
    # Hash array shape, data type, and raw bytes for both inputs.
    h = sha256()
    for array in (base, queries):
        array = np.ascontiguousarray(array)
        h.update(str(array.shape).encode())
        h.update(str(array.dtype).encode())
        h.update(memoryview(array).cast("B"))
    return h.hexdigest()[:16]


def ground_truth_file(
    output_dir: Path, name: str, n_base: int, n_queries: int, k: int, metric: str, fingerprint: str
) -> Path:
    """Construct a unique cache path for exact search results.

    Input: Output directory, dataset name, sizes, k, metric, and fingerprint.
    Output: Path to the ground-truth NPZ file.
    """
    safe = "".join(char if char.isalnum() or char in "-_" else "_" for char in name)
    return Path(output_dir) / f"{safe}_n{n_base}_q{n_queries}_k{k}_{metric}_{fingerprint}.npz"


def get_ground_truth(
    base: np.ndarray,
    queries: np.ndarray,
    *,
    metric: str,
    k: int,
    dataset_name: str,
    output_dir: Path = Path("results/ground_truth"),
    chunk_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray, Path, bool]:
    """Load valid cached exact neighbours or compute and save them.

    Input: Base and query arrays, metric, k, dataset name, cache directory, chunk size.
    Output: Neighbour IDs, distances, cache path, and cache-hit flag.
    """
    if not 1 <= k <= len(base):
        raise ValueError("k must fit the database")
    output_dir = Path(output_dir)
    fingerprint = _fingerprint(base, queries)
    path = ground_truth_file(
        output_dir, dataset_name, len(base), len(queries), k, metric, fingerprint
    )
    # Reuse cached results only if the version and output shapes match.
    if path.exists():
        with np.load(path) as saved:
            ids, ds = saved["neighbors"], saved["distances"]
            version = saved["version"].item() if "version" in saved else None
        if (
            version == GROUND_TRUTH_VERSION
            and ids.shape == (len(queries), k)
            and ds.shape == ids.shape
        ):
            return ids, ds, path, True
    output_dir.mkdir(parents=True, exist_ok=True)
    # Compute exact top-k results for the actual database subset.
    exact = BruteForceKNN(metric=metric, chunk_size=chunk_size).fit(base)
    neighbors = np.empty((len(queries), k), dtype=np.int64)
    distances = np.empty((len(queries), k), dtype=np.float32)
    for i, query in enumerate(queries):
        ids, ds = exact.query(query, k=k)
        neighbors[i], distances[i] = ids[0], ds[0]
    # Save exact results and cache metadata for reproducible reuse.
    np.savez_compressed(
        path,
        neighbors=neighbors,
        distances=distances,
        metric=np.asarray(metric),
        fingerprint=np.asarray(fingerprint),
        version=np.asarray(GROUND_TRUTH_VERSION),
    )
    return neighbors, distances, path, False
