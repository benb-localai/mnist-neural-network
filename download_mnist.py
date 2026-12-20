#!/usr/bin/env python3
"""Lädt die MNIST-Daten (IDX-Format) in ./mnist_data/."""

import os
import urllib.request
from pathlib import Path

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = [
    "train-images.idx3-ubyte",
    "train-labels.idx1-ubyte",
    "t10k-images.idx3-ubyte",
    "t10k-labels.idx1-ubyte",
]

DATA_DIR = Path("mnist_data")


def main():
    DATA_DIR.mkdir(exist_ok=True)
    for fname in FILES:
        dest = DATA_DIR / fname
        if dest.exists():
            print(f"  ✓ {fname} (schon da, {dest.stat().st_size / 1e6:.1f} MB)")
            continue
        url = BASE_URL + fname
        print(f"  ↓ {fname} ...", flush=True)
        urllib.request.urlretrieve(url, dest)
        size_mb = dest.stat().st_size / 1e6
        print(f"    {size_mb:.1f} MB")
    print("\nFertig! Alle MNIST-Daten in ./mnist_data/")


if __name__ == "__main__":
    main()
