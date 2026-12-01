"""Dataset download, metric inference, and HDF5 subset loading."""

import argparse
from pathlib import Path
from urllib.request import urlretrieve, build_opener, install_opener

import h5py
import numpy as np

# Configure the User-Agent for compatibility with the ANN-Benchmarks server.
# Reference: https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py
opener = build_opener()
opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
install_opener(opener)

# ANN-Benchmarks download URLs for SIFT-128 and GloVe-100.
DATASET_URLS = {
    "sift": "https://ann-benchmarks.com/sift-128-euclidean.hdf5",
    "glove": "https://ann-benchmarks.com/glove-100-angular.hdf5",
}


def download_dataset(dataset="both", output_dir="data"):
    """Download missing ANN-Benchmarks datasets and remove incomplete downloads.

    Input: Dataset name (sift, glove, or both) and output directory.
    Output: HDF5 files saved locally; no return value.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if dataset not in {"sift", "glove", "both"}:
        raise ValueError("Dataset must be 'sift', 'glove', or 'both'")
    selected = DATASET_URLS.keys() if dataset == "both" else [dataset]
    # Skip existing files and download only missing datasets.
    for name in selected:
        url = DATASET_URLS[name]
        dest = output_dir / url.rsplit("/", 1)[-1]
        if dest.exists():
            print(f"Already exists: {dest}")
            continue
        print(f"Downloading {name}: {url}", flush=True)
        try:
            urlretrieve(url, dest)
        # Remove partial files so a subsequent download can restart safely.
        except Exception:
            dest.unlink(missing_ok=True)
            raise
        print(f"Downloaded: {dest}")


def infer_metric(path: str | Path) -> str:
    """Infer the distance metric from HDF5 metadata or the filename.

    Input: Path to an HDF5 dataset.
    Output: Metric name: cosine or euclidean.
    """
    # Read dataset information without modifying the HDF5 file.
    with h5py.File(path, "r") as f:
        attr = f.attrs.get("distance", "")

    if isinstance(attr, bytes):
        attr = attr.decode()
    attr = str(attr).lower()
    if attr in {"angular", "cosine"}:
        return "cosine"
    if attr in {"euclidean", "l2"}:
        return "euclidean"
    # Use the filename as a fallback when the metadata is unrecognized.
    name = str(path).lower()
    if "glove" in name or "angular" in name or "cosine" in name:
        return "cosine"
    if "sift" in name or "euclidean" in name:
        return "euclidean"
    raise ValueError("Cannot infer distance metric")


def load_hdf5(path: str | Path, n_base=10_000, n_queries=100):
    """Load the requested database and query subsets.

    Input: HDF5 path, number of base vectors, and number of queries.
    Output: Base (n_base, d), queries (n_queries, d), and official neighbour IDs or None.
    """
    with h5py.File(path, "r") as f:
        total_base = len(f["train"])
        if not 1 <= n_base <= total_base:
            raise ValueError(f"n_base must be between 1 and {total_base}")
        if not 1 <= n_queries <= len(f["test"]):
            raise ValueError(f"n_queries must be between 1 and {len(f['test'])}")
        # Read only the requested rows as float32 vectors.
        base = np.asarray(f["train"][:n_base], dtype=np.float32)
        queries = np.asarray(f["test"][:n_queries], dtype=np.float32)
        # Official ground truth is valid only for the full dataset.
        truth = (
            np.asarray(f["neighbors"][:n_queries], dtype=np.int64)
            if n_base == total_base and "neighbors" in f
            else None
        )
    return base, queries, truth


def main():
    """Run the dataset downloader from the command line.

    Input: CLI arguments specifying dataset and output directory.
    Output: Downloaded dataset files; no return value.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["sift", "glove", "both"],
        default="both",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
    )
    args = parser.parse_args()
    download_dataset(args.dataset, args.output_dir)


if __name__ == "__main__":
    main()
