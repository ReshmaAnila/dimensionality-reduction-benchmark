# Dimensionality Reduction Benchmark: PCA, t-SNE and UMAP

[![Tests](https://github.com/ReshmaAnila/dimensionality-reduction-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/ReshmaAnila/dimensionality-reduction-benchmark/actions/workflows/tests.yml)

**When you squeeze thousands of image pixels into a 2D map, which method can you trust?**

My MSc Data Science dissertation research compares three ways of simplifying high-dimensional data on handwritten digits (MNIST) and faces (LFW and Olivetti), using **Python, scikit-learn, UMAP and HDBSCAN**.

![Three maps of 12,000 handwritten digits. PCA overlaps the digits, while t-SNE and UMAP form separate groups](charts/maps.png)

## Where this is useful

The same methods are used to explore customer segments, survey answers, medical images and text. They produce attractive maps, which is the danger: people trust a clear picture even when it is misleading.

The challenge was making the comparison fair. Each method has its own settings, the datasets range from 400 to 12,000 images, and one change in scaling can hide the effect you are trying to measure.

**Skills shown:** Python, scikit-learn, UMAP, clustering, choosing the right measure, designing and checking experiments

## Key findings

1. **t-SNE kept local structure best on every dataset**, with trustworthiness from 0.894 to 0.989.
2. **UMAP kept overall neighbourhoods best.** It had the highest continuity in every like-for-like comparison, from 0.918 to 0.980.
3. **PCA is a fast first step, not a good 2D map.** Its trustworthiness was only 0.673 to 0.862.
4. **Faces in real photos were hardest.** On LFW, clustering the t-SNE map gave negative silhouette scores, so there were no clear groups.
5. **Neat clusters are not always correct.** In the re-run, UMAP after PCA matched the real digits best, but its agreement score (ARI) was still only 0.643 out of 1.

![Dot chart: t-SNE has the highest trustworthiness on all five datasets and PCA the lowest](charts/trustworthiness.png)

## Which method should you use?

| You want to | Use |
|---|---|
| Explore small, local groups | t-SNE |
| See groups and how they relate, or cluster them afterwards | UMAP, after PCA |
| Compress data quickly before another step | PCA |

## Research results

| Dataset | Size | Method | Trustworthiness | Continuity |
|---|---|---|---:|---:|
| MNIST 3K | 3,000 × 784 | PCA | 0.744 | 0.925 |
| | | t-SNE | **0.986** | 0.971 |
| | | UMAP | 0.960 | **0.972** |
| MNIST 6K | 6,000 × 784 | PCA | 0.738 | 0.934 |
| | | t-SNE | **0.989** | 0.976 |
| | | UMAP | 0.961 | **0.978** |
| MNIST 12K | 12,000 × 784 | PCA | 0.673 | see below |
| | | t-SNE | **0.983** | 0.979 |
| | | UMAP | 0.938 | **0.980** |
| LFW pairs | 2,200 × 5,828 | PCA | 0.777 | 0.914 |
| | | t-SNE | **0.894** | 0.876 |
| | | UMAP | 0.805 | **0.918** |
| Olivetti faces | 400 × 4,096 | PCA | 0.862 | 0.934 |
| | | t-SNE | **0.977** | 0.960 |
| | | UMAP | 0.971 | **0.972** |

*Trustworthiness* asks whether points that look close really are close. *Continuity* asks whether close points stay close. Both use 5 neighbours.

## Corrections made after the dissertation

The notebooks were reviewed later, and the MNIST tests were re-run on new random samples with [one consistent set of measures](src/metrics.py).

- **A wrong continuity value.** The 12K notebook reports 0.0135 for PCA. That number is neighbour overlap, a different and much stricter measure. In the re-run, PCA scored 0.942 for continuity and 0.0145 for overlap.
- **Different scaling.** The 3K and 6K notebooks use min-max scaling, and 12K uses standard scaling. [Testing both](results/scaling_check.csv) on the same images moved PCA from 0.740 to 0.671. The lower 12K scores are therefore mostly due to scaling, not size.
- **Untested digit clusters.** The original MNIST files had no digit labels. The re-run uses labels, so clusters are now checked against real digits.

The re-run otherwise agreed with the original results. For example, t-SNE scored 0.983 on 12,000 images both times. See the [re-run results](results/mnist_rerun.csv).

## Notebooks

| Notebook | Data |
|---|---|
| [01_mnist_3k](notebooks/01_mnist_3k.ipynb) | 3,000 digits, with tuning and stability tests |
| [02_mnist_6k](notebooks/02_mnist_6k.ipynb) | 6,000 digits, with tuning and K-means |
| [03_mnist_12k](notebooks/03_mnist_12k.ipynb) | 12,000 digits, with HDBSCAN and K-means |
| [04_lfw_pairs](notebooks/04_lfw_pairs.ipynb) | 2,200 pairs of face photos |
| [05_olivetti_faces](notebooks/05_olivetti_faces.ipynb) | 400 photos of 40 people |

## Run the benchmark

```bash
pip install -r requirements.txt
python src/benchmark.py 3000 6000 12000  # about 5 minutes
python src/scaling_check.py
python src/charts.py
```

To run the tests: `pip install pytest`, then `pytest`.

## Limitations

- The original notebooks read local CSV files that are not included, so they won't run as they are. The scripts in `src/` download MNIST and run from start to finish.
- The re-run covers MNIST only. The LFW and Olivetti results come from the original notebooks.
- Silhouette scores are calculated on the 2D map, so they show how neat a map looks, not how correct it is.
- "Gabriel 1-NN error" in the notebooks is the share of points whose nearest neighbour changes. It does not use a Gabriel graph.

## Data

- **MNIST:** Y. LeCun, C. Cortes and C. Burges
- **Labelled Faces in the Wild:** University of Massachusetts, Amherst
- **Olivetti faces:** AT&T Laboratories Cambridge

No datasets or photos of individual people are included in this repository.
