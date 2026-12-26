"""Compare PCA, t-SNE and UMAP on MNIST, with and without PCA first.

Usage: python src/benchmark.py 3000 6000 12000
"""
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from data import mnist_sample
from metrics import continuity, nearest_neighbour_error, neighbour_overlap, trustworthiness

ROOT = Path(__file__).resolve().parent.parent
SEED = 42


def pca(x, n):
    return PCA(n_components=n, random_state=SEED).fit_transform(x)


def tsne(x):
    return TSNE(perplexity=30, learning_rate=200, init="pca", random_state=SEED).fit_transform(x)


def umap(x):
    from umap import UMAP
    return UMAP(n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(x)


METHODS = {
    "PCA": lambda x: pca(x, 2),
    "t-SNE": tsne,
    "UMAP": umap,
    "PCA(50) + t-SNE": lambda x: tsne(pca(x, 50)),
    "PCA(50) + UMAP": lambda x: umap(pca(x, 50)),
}


def evaluate(x, digits, name):
    start = time.perf_counter()
    low = METHODS[name](x)
    seconds = time.perf_counter() - start
    clusters = KMeans(n_clusters=10, n_init=10, random_state=SEED).fit_predict(low)
    return low, {
        "images": len(x), "method": name, "seconds": round(seconds, 1),
        "trustworthiness": round(trustworthiness(x, low), 4),
        "continuity": round(continuity(x, low), 4),
        "neighbour_overlap": round(neighbour_overlap(x, low), 4),
        "nearest_neighbour_error": round(nearest_neighbour_error(x, low), 4),
        "silhouette": round(float(silhouette_score(low, clusters)), 4),
        "match_with_digits_ari": round(float(adjusted_rand_score(digits, clusters)), 4),
    }


def main(sizes):
    warnings.filterwarnings("ignore")
    umap(mnist_sample(500)[0])  # The first UMAP call compiles code, so keep it out of the timings.
    (ROOT / "results").mkdir(exist_ok=True)
    rows, maps = [], []
    for n in sizes:
        pixels, digits = mnist_sample(n)
        x = StandardScaler().fit_transform(pixels)
        for name in METHODS:
            low, row = evaluate(x, digits, name)
            rows.append(row)
            print(row, flush=True)
            if n == max(sizes):
                maps.append(pd.DataFrame({"method": name, "x": low[:, 0], "y": low[:, 1],
                                          "digit": digits}))
    pd.DataFrame(rows).to_csv(ROOT / "results" / "mnist_rerun.csv", index=False)
    pd.concat(maps).round(3).to_csv(ROOT / "results" / "maps.csv.gz", index=False)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [3000, 6000, 12000])
