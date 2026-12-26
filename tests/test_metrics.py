import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from metrics import continuity, nearest_neighbour_error, neighbour_overlap, trustworthiness

X = np.random.default_rng(0).normal(size=(200, 2))
SHUFFLED = np.random.default_rng(1).permutation(X)


def test_perfect_map_scores_perfectly():
    assert trustworthiness(X, X * 3) == 1
    assert continuity(X, X * 3) == 1
    assert neighbour_overlap(X, X * 3) == 1
    assert nearest_neighbour_error(X, X * 3) == 0


def test_random_map_scores_badly():
    assert trustworthiness(X, SHUFFLED) < 0.6
    assert neighbour_overlap(X, SHUFFLED) < 0.1
    assert nearest_neighbour_error(X, SHUFFLED) > 0.9


def test_continuity_is_trustworthiness_with_spaces_swapped():
    low = X[:, :1]
    assert continuity(X, low) == trustworthiness(low, X)


def test_overlap_is_not_continuity():
    # Dropping a dimension keeps points roughly close but changes exact neighbours.
    low = X[:, :1]
    assert continuity(X, low) > 0.8 > neighbour_overlap(X, low)
