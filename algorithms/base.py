"""Common interface shared by all nearest-neighbour search indexes."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ANNIndex(ABC):
    """Interface implemented by every search algorithm in this package.

    Each index is built once with ``fit`` and then answers k-nearest-neighbour
    queries with ``query``. ``index_bytes`` reports the estimated memory of the
    built index, which the experiments use for the memory comparison. Sharing
    one interface lets the benchmark, demo and tests treat all five algorithms
    the same way.
    """

    @abstractmethod
    def fit(self, vectors: np.ndarray) -> "ANNIndex":
        """Build the index from an (n, d) database matrix and return self."""

    @abstractmethod
    def query(self, queries: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Return (ids, distances), each of shape (m, k), for m query vectors."""

    @property
    @abstractmethod
    def index_bytes(self) -> int:
        """Estimated memory of the built index in bytes (0 before ``fit``)."""
