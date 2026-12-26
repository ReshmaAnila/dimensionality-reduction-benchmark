"""Download the public MNIST files and draw reproducible samples."""
import gzip
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
BASE = "https://raw.githubusercontent.com/fgnt/mnist/master/"


def _read(name, offset):
    path = DATA / name
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        urlretrieve(BASE + name, path)
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=offset)


def mnist_sample(n, seed=42):
    """Return n random training images (as rows of 784 pixels) and their digit labels."""
    images = _read("train-images-idx3-ubyte.gz", 16).reshape(-1, 784)
    labels = _read("train-labels-idx1-ubyte.gz", 8)
    index = np.random.default_rng(seed).choice(len(images), n, replace=False)
    return images[index].astype(float), labels[index]
