#!/usr/bin/env python3
"""
Lädt die MNIST-Daten (IDX-Format) in ./mnist_data/

Quellen:
  1. http://yann.lecun.com/exdb/mnist/  (Original, .gz)
  2. https://github.com/fgnt/mnist       (GitHub-Mirror, .gz)
  3. https://storage.googleapis.com/cvdf-datasets/mnist/  (Google, unkomprimiert)

Die Dateien werden als .gz heruntergeladen und entpackt.
"""

import gzip
import os
import shutil
import urllib.request
from pathlib import Path

DATA_DIR = Path("mnist_data")

# (dateiname, anzahl_samples) – für Validierung
FILES = [
    ("train-images.idx3-ubyte", 60000),
    ("train-labels.idx1-ubyte", 60000),
    ("t10k-images.idx3-ubyte", 10000),
    ("t10k-labels.idx1-ubyte", 10000),
]

# Priorität: erst Google (unkomprimiert), dann fgnt-Mirror (.gz)
SOURCES = {
    "train-images.idx3-ubyte": [
        "https://storage.googleapis.com/cvdf-datasets/mnist/train-images.idx3-ubyte",
        "https://raw.githubusercontent.com/fgnt/mnist/master/train-images-idx3-ubyte.gz",
    ],
    "train-labels.idx1-ubyte": [
        "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels.idx1-ubyte",
        "https://raw.githubusercontent.com/fgnt/mnist/master/train-labels-idx1-ubyte.gz",
    ],
    "t10k-images.idx3-ubyte": [
        "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images.idx3-ubyte",
        "https://raw.githubusercontent.com/fgnt/mnist/master/t10k-images-idx3-ubyte.gz",
    ],
    "t10k-labels.idx1-ubyte": [
        "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels.idx1-ubyte",
        "https://raw.githubusercontent.com/fgnt/mnist/master/t10k-labels-idx1-ubyte.gz",
    ],
}


def validate(fname: str, expected_samples: int) -> bool:
    """Prüft den Magic-Header und die Anzahl der Samples."""
    import struct
    path = DATA_DIR / fname
    if not path.exists():
        return False
    with open(path, "rb") as f:
        magic_raw = f.read(4)
    magic = struct.unpack(">I", magic_raw)[0]
    if fname.endswith("images.idx3-ubyte"):
        if magic != 2051:
            return False
        with open(path, "rb") as f:
            f.read(4)  # magic
            num = struct.unpack(">I", f.read(4))[0]
    else:
        if magic != 2049:
            return False
        with open(path, "rb") as f:
            f.read(4)  # magic
            num = struct.unpack(">I", f.read(4))[0]
    return num == expected_samples


def download_one(fname: str, expected_samples: int):
    """Lädt eine Datei mit Fallback auf den Mirror."""
    dest = DATA_DIR / fname

    if validate(fname, expected_samples):
        size_mb = dest.stat().st_size / 1e6
        print(f"  ✓ {fname} (schon da, {size_mb:.1f} MB)")
        return

    urls = SOURCES[fname]
    for url in urls:
        is_gz = url.endswith(".gz")
        tmp = DATA_DIR / (fname + ".tmp" if not is_gz else fname + ".gz")
        print(f"  ↓ {fname} ...", flush=True)
        try:
            urllib.request.urlretrieve(url, tmp)
        except Exception as e:
            print(f"    ✗ fehlgeschlagen: {e}")
            if tmp.exists():
                tmp.unlink()
            continue

        if is_gz:
            print(f"    entpacke ...")
            with gzip.open(tmp, "rb") as f_in:
                with open(dest, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
            tmp.unlink()
        else:
            tmp.rename(dest)

        if validate(fname, expected_samples):
            size_mb = dest.stat().st_size / 1e6
            print(f"    ✓ {size_mb:.1f} MB")
            return
        else:
            print(f"    ✗ Validierung fehlgeschlagen")
            dest.unlink()

    print(f"  ✗ {fname}: alle Quellen fehlgeschlagen!")


def main():
    DATA_DIR.mkdir(exist_ok=True)
    print("MNIST-Daten herunterladen ...\n")
    for fname, expected in FILES:
        download_one(fname, expected)
    print("\nFertig! Alle MNIST-Daten in ./mnist_data/")


if __name__ == "__main__":
    main()