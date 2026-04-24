import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn import datasets
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Load & Preprocess ────────────────────────────────────────────────
iris = datasets.load_iris()
X = iris.data          # ใช้ทั้ง 4 features
y = iris.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)


# ── K-Means from scratch ─────────────────────────────────────────────
def kmeans_from_scratch(X, k, max_iters=100):
    np.random.seed(42)
    indices = np.random.choice(X.shape[0], k, replace=False)
    centroids = X[indices].copy()
    snapshots = []

    for i in range(max_iters):
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)
        snapshots.append((i + 1, centroids.copy(), labels.copy()))

        new_centroids = np.array([X[labels == j].mean(axis=0) if np.any(labels == j)
                                  else centroids[j] for j in range(k)])
        if np.allclose(centroids, new_centroids):
            print(f"  Converged at iteration {i + 1}")
            break
        centroids = new_centroids

    inertia = sum(np.sum((X[labels == j] - centroids[j]) ** 2)
                  for j in range(k) if np.any(labels == j))
    return centroids, labels, inertia, snapshots


def compute_inertia(X, labels, centroids):
    return sum(np.sum((X[labels == j] - centroids[j]) ** 2)
               for j in range(len(centroids)) if np.any(labels == j))


# ── Elbow + Silhouette ───────────────────────────────────────────────
def plot_elbow_silhouette(X, k_range=range(2, 11)):
    inertias, silhouettes = [], []
    for k in k_range:
        _, labels, inertia, _ = kmeans_from_scratch(X, k)
        inertias.append(inertia)
        silhouettes.append(silhouette_score(X, labels))

    _, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(list(k_range), inertias, 'o-', color='steelblue')
    axes[0].set_xlabel('Number of Clusters (k)', fontsize=12)
    axes[0].set_ylabel('Inertia', fontsize=12)
    axes[0].set_title('Elbow Method', fontsize=13, fontweight='bold')
    axes[0].axvline(x=3, color='red', linestyle='--', label='k=3 (chosen)')
    axes[0].legend()

    axes[1].plot(list(k_range), silhouettes, 'o-', color='coral')
    axes[1].set_xlabel('Number of Clusters (k)', fontsize=12)
    axes[1].set_ylabel('Silhouette Score', fontsize=12)
    axes[1].set_title('Silhouette Score', fontsize=13, fontweight='bold')
    axes[1].axvline(x=3, color='red', linestyle='--', label='k=3 (chosen)')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'elbow_silhouette.png'), dpi=150)
    plt.close()


# ── Step-by-step visualization ───────────────────────────────────────
def plot_steps(snapshots, X_pca):
    n = len(snapshots)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    _, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = np.array(axes).flatten()

    for idx, (iteration, _, lbls) in enumerate(snapshots):
        ax = axes[idx]
        ax.scatter(X_pca[:, 0], X_pca[:, 1], c=lbls, cmap='viridis', alpha=0.6)
        ax.set_title(f'Iteration {iteration}')
        ax.set_xlabel('PCA 1')
        ax.set_ylabel('PCA 2')

    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle('K-Means Clustering Steps (PCA projection)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'kmeans_steps.png'), dpi=150)
    plt.close()


# ── Comparison with sklearn ──────────────────────────────────────────
def plot_comparison(my_labels, sk_labels, X_pca):
    _, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=my_labels, cmap='viridis', alpha=0.7)
    axes[0].set_title('K-Means (from scratch)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('PCA 1')
    axes[0].set_ylabel('PCA 2')

    axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=sk_labels, cmap='viridis', alpha=0.7)
    axes[1].set_title('sklearn KMeans', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('PCA 1')
    axes[1].set_ylabel('PCA 2')

    plt.suptitle('K-Means (from scratch) vs sklearn KMeans', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'comparison.png'), dpi=150)
    plt.close()


# ── Main ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    k = 3
    print(f"Dataset: Iris ({X.shape[0]} samples, {X.shape[1]} features)")
    print(f"Running K-Means (from scratch) with k={k}...\n")

    # From scratch
    centroids, my_labels, my_inertia, snapshots = kmeans_from_scratch(X_scaled, k)
    my_sil = silhouette_score(X_scaled, my_labels)

    print("========== K-Means (from scratch) ==========")
    print(f"  Inertia         : {my_inertia:.4f}")
    print(f"  Silhouette Score: {my_sil:.4f}")
    for j in range(k):
        print(f"  Cluster {j}       : {np.sum(my_labels == j)} samples")

    # sklearn
    sk_model = SklearnKMeans(n_clusters=k, random_state=42, n_init=10)
    sk_model.fit(X_scaled)
    sk_labels = sk_model.labels_
    sk_sil = silhouette_score(X_scaled, sk_labels)

    print("\n========== sklearn KMeans ==========")
    print(f"  Inertia         : {sk_model.inertia_:.4f}")
    print(f"  Silhouette Score: {sk_sil:.4f}")
    for j in range(k):
        print(f"  Cluster {j}       : {np.sum(sk_labels == j)} samples")

    # Plots
    print("\nGenerating plots...")
    plot_steps(snapshots, X_pca)
    plot_elbow_silhouette(X_scaled)
    plot_comparison(my_labels, sk_labels, X_pca)
    print("Graphs saved: kmeans_steps.png, elbow_silhouette.png, comparison.png")
