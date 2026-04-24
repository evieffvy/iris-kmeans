# Iris Clustering — K-Means from Scratch

A machine learning project that implements the **K-Means clustering algorithm from scratch** (without using sklearn's KMeans) on the Iris dataset, validated against sklearn's implementation.

## Overview

| | |
|---|---|
| **Dataset** | Iris (150 samples, 4 features) |
| **Algorithm** | K-Means (from scratch) |
| **Optimal k** | 3 (determined by Elbow Method) |
| **Preprocessing** | StandardScaler + PCA (for visualization) |

## Results (k=3)

|  | Inertia | Silhouette Score |
|---|---|---|
| **K-Means (from scratch)** | 140.03 | 0.4630 |
| **sklearn KMeans** | 139.82 | 0.4599 |

> Results closely match sklearn — validating the correctness of the from-scratch implementation.

## How It Works

1. **Preprocess** — Standardize all 4 features, apply PCA for 2D visualization
2. **Initialize** — Randomly select k data points as initial centroids
3. **Assign** — Assign each point to the nearest centroid (Euclidean distance)
4. **Update** — Recalculate centroids as the mean of each cluster
5. **Repeat** — Until centroids converge
6. **Evaluate** — Compare Inertia and Silhouette Score against sklearn

## Output Graphs

- `kmeans_steps.png` — Step-by-step clustering iterations (PCA projection)
- `elbow_silhouette.png` — Elbow Method and Silhouette Score for k=2–10
- `comparison.png` — Side-by-side comparison with sklearn KMeans

## Requirements

```bash
pip install numpy matplotlib scikit-learn
```

## Run

```bash
python main.py
```
