
import numpy as np
import matplotlib.pyplot as plt
import os
import time
import json

os.makedirs("results_svd", exist_ok=True)

# ==========================================
# 1. Load dataset
# ==========================================

data = np.load("data/bloodmnist.npz")

train_images = data["train_images"]
train_labels = data["train_labels"].flatten()

test_images = data["test_images"]
test_labels = data["test_labels"].flatten()

print("Training images:", train_images.shape)
print("Testing images:", test_images.shape)

X = train_images.reshape(len(train_images), -1)
X = X.astype(np.float64).T / 255.0

X_test = test_images.reshape(len(test_images), -1)
X_test = X_test.astype(np.float64).T / 255.0

p, N = X.shape

print("Data matrix shape:", X.shape)
print("Number of features:", p)
print("Number of samples:", N)


# ==========================================
# 2. Mean centering
# ==========================================

mean_image = np.mean(X, axis=1, keepdims=True)

X_centered = X - mean_image
X_test_centered = X_test - mean_image


# ==========================================
# 3. Singular Value Decomposition
# ==========================================

start = time.perf_counter()

U, singular_values, Vt = np.linalg.svd(
    X_centered,
    full_matrices=False
)

# Principal components
eigenvectors = U

# Convert singular values to covariance eigenvalues
eigenvalues = singular_values ** 2 / (N - 1)

pca_time = time.perf_counter() - start

print("PCA-SVD computation time:", pca_time)
print("U shape:", U.shape)
print("Singular values shape:", singular_values.shape)
print("Vt shape:", Vt.shape)

# Vt is not required for subsequent experiments
del Vt


# ==========================================
# 4. Explained variance
# ==========================================

explained_variance = eigenvalues / np.sum(eigenvalues)
cumulative_variance = np.cumsum(explained_variance)

variance_thresholds = {}

for threshold in [0.90, 0.95, 0.99]:

    d = int(
        np.searchsorted(cumulative_variance, threshold) + 1
    )

    variance_thresholds[str(int(threshold * 100))] = d

    print(
        f"{threshold * 100:.0f}% variance: "
        f"{d} principal components"
    )


# ==========================================
# 5. Visualize mean image
# ==========================================

plt.figure(figsize=(4, 4))
plt.imshow(mean_image.reshape(28, 28, 3))
plt.title("Mean Blood Cell Image")
plt.axis("off")
plt.tight_layout()
plt.savefig("results_svd/mean_image.png", dpi=300)
plt.close()


# ==========================================
# 6. Visualize principal components
# ==========================================

fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for i, ax in enumerate(axes.flat):

    component = eigenvectors[:, i].reshape(28, 28, 3)

    component = (
        (component - component.min()) /
        (component.max() - component.min() + 1e-12)
    )

    ax.imshow(component)
    ax.set_title(f"PC {i + 1}")
    ax.axis("off")

plt.tight_layout()
plt.savefig(
    "results_svd/principal_components.png",
    dpi=300
)
plt.close()


# ==========================================
# 7. Eigenvalue distribution
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    np.arange(1, len(eigenvalues) + 1),
    eigenvalues
)

plt.xlabel("Principal Component")
plt.ylabel("Eigenvalue")
plt.title("PCA-SVD: Eigenvalue Distribution")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results_svd/eigenvalues.png", dpi=300)
plt.close()


# ==========================================
# 8. Cumulative explained variance
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    np.arange(1, len(eigenvalues) + 1),
    cumulative_variance * 100
)

for threshold in [90, 95, 99]:
    plt.axhline(
        threshold,
        linestyle="--",
        label=f"{threshold}%"
    )

plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance (%)")
plt.title("PCA-SVD: Cumulative Explained Variance")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    "results_svd/explained_variance.png",
    dpi=300
)
plt.close()


# ==========================================
# 9. Two-dimensional PCA projection
# ==========================================

P2 = eigenvectors[:, :2]
Z2 = P2.T @ X_test_centered

class_names = [
    "Basophil",
    "Eosinophil",
    "Erythroblast",
    "Immature Granulocyte",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
    "Platelet"
]

plt.figure(figsize=(10, 7))

for c in range(8):

    mask = test_labels == c

    plt.scatter(
        Z2[0, mask],
        Z2[1, mask],
        s=8,
        alpha=0.5,
        label=class_names[c]
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("BloodMNIST: PCA-SVD 2D Projection")
plt.legend()
plt.tight_layout()
plt.savefig(
    "results_svd/pca_2d_projection.png",
    dpi=300
)
plt.close()


# ==========================================
# 10. Image reconstruction
# ==========================================

dimensions = [5, 10, 20, 50, 100, 200, 500]

sample_indices = [
    np.where(test_labels == c)[0][0]
    for c in range(8)
]

fig, axes = plt.subplots(
    8, len(dimensions) + 1,
    figsize=(16, 14)
)

for i, sample_idx in enumerate(sample_indices):

    original = X_test[:, sample_idx]
    centered = X_test_centered[:, sample_idx]

    axes[i, 0].imshow(original.reshape(28, 28, 3))
    axes[i, 0].set_title("Original")
    axes[i, 0].set_ylabel(class_names[i])
    axes[i, 0].set_xticks([])
    axes[i, 0].set_yticks([])

    for j, d in enumerate(dimensions):

        P_d = eigenvectors[:, :d]

        z = P_d.T @ centered

        reconstructed = (
            P_d @ z + mean_image.flatten()
        )

        reconstructed = np.clip(reconstructed, 0, 1)

        axes[i, j + 1].imshow(
            reconstructed.reshape(28, 28, 3)
        )

        axes[i, j + 1].set_title(f"d = {d}")
        axes[i, j + 1].axis("off")

plt.tight_layout()
plt.savefig(
    "results_svd/reconstruction.png",
    dpi=300
)
plt.close()


# ==========================================
# 11. Reconstruction error
# ==========================================

reconstruction_errors = []
experiment_results = []

for d in dimensions:

    P_d = eigenvectors[:, :d]

    # Projection
    Z = P_d.T @ X_test_centered

    # Reconstruction
    X_reconstructed = P_d @ Z + mean_image

    # MSE computed without clipping
    mse = float(
        np.mean((X_test - X_reconstructed) ** 2)
    )

    compression = (1 - d / p) * 100

    retained_variance = float(
        cumulative_variance[d - 1] * 100
    )

    reconstruction_errors.append(mse)

    experiment_results.append({
        "components": d,
        "mse": mse,
        "dimensionality_reduction_percent": compression,
        "explained_variance_percent": retained_variance
    })

    print(
        f"Components: {d:4d} | "
        f"MSE: {mse:.6f} | "
        f"Dimensionality reduction: {compression:.2f}% | "
        f"Variance retained: {retained_variance:.2f}%"
    )

plt.figure(figsize=(8, 5))
plt.plot(dimensions, reconstruction_errors, marker="o")
plt.xlabel("Number of Principal Components")
plt.ylabel("Mean Squared Reconstruction Error")
plt.title("PCA-SVD: Reconstruction Error")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    "results_svd/reconstruction_error.png",
    dpi=300
)
plt.close()


# ==========================================
# 12. Save PCA-SVD model
# ==========================================

np.savez(
    "results_svd/pca_model.npz",
    mean=mean_image,
    eigenvalues=eigenvalues,
    eigenvectors=eigenvectors,
    singular_values=singular_values,
    explained_variance=explained_variance,
    cumulative_variance=cumulative_variance
)


# ==========================================
# 13. Save experimental results as JSON
# ==========================================

summary = {
    "method": "PCA-SVD",
    "dataset": "BloodMNIST",
    "training_samples": int(N),
    "test_samples": int(X_test.shape[1]),
    "original_dimensions": int(p),
    "computation_time_seconds": float(pca_time),
    "variance_thresholds": variance_thresholds,
    "reconstruction_results": experiment_results
}

with open("results_svd/summary.json", "w") as f:
    json.dump(summary, f, indent=4)


print("\nPCA-SVD experiment completed.")
print("All results saved in results_svd/")
