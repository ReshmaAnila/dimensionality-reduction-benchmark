"""One consistent set of quality measures for comparing 2D maps."""
import numpy as np
from sklearn.manifold import trustworthiness as _trustworthiness
from sklearn.neighbors import NearestNeighbors


def trustworthiness(high, low, k=5):
    """Are points that look close in the map really close in the original data?"""
    return float(_trustworthiness(high, low, n_neighbors=k))


def continuity(high, low, k=5):
    """Do points that are close in the original data stay close in the map?

    Continuity is trustworthiness with the two spaces swapped.
    """
    return float(_trustworthiness(low, high, n_neighbors=k))


def neighbours(x, k):
    """The k nearest neighbours of every point, not counting the point itself."""
    return NearestNeighbors(n_neighbors=k).fit(x).kneighbors(return_distance=False)


def neighbour_overlap(high, low, k=5):
    """Share of each point's k nearest neighbours that is kept. Not the same as continuity."""
    a, b = neighbours(high, k), neighbours(low, k)
    return float(np.mean([len(set(i) & set(j)) / k for i, j in zip(a, b)]))


def nearest_neighbour_error(high, low):
    """Share of points whose single nearest neighbour changes. Lower is better."""
    return float(np.mean(neighbours(high, 1) != neighbours(low, 1)))
