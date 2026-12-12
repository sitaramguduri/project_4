
import numpy as np
import matplotlib.pyplot as plt
import os
import time
import json

os.makedirs("results", exist_ok=True)

# ==========================================
# 1. Load the dataset
# ==========================================

data = np.load("data/bloodmnist.npz")

train_images = data["train_images"]
train_labels = data["train_labels"].flatten()

test_images = data["test_images"]
test_labels = data["test_labels"].flatten()

print("Training images:", train_images.shape)
print("Testing images:", test_images.shape)

# Flatten images and normalize pixel values
# X shape: (features, samples)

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
# 3. Compute covariance matrix
# ==========================================

start = time.perf_counter()

C = (X_centered @ X_centered.T) / (N - 1)

print("Covariance matrix shape:", C.shape)


# ==========================================
# 4. Eigendecomposition
# ==========================================

eigenvalues, eigenvectors = np.linalg.eigh(C)

# Sort eigenvalues in decreasing order
idx = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

# Remove tiny negative values from numerical errors
eigenvalues = np.maximum(eigenvalues, 0)

pca_time = time.perf_counter() - start

print("PCA-Eigen computation time:", pca_time)
print("Eigenvectors shape:", eigenvectors.shape)


# ==========================================
# 5. Explained variance
# ==========================================

explained_variance = eigenvalues / np.sum(eigenvalues)
cumulative_variance = np.cumsum(explained_variance)

variance_thresholds = {}

for threshold in [0.90, 0.95, 0.99]:

    d = int(np.searchsorted(cumulative_variance, threshold) + 1)

    variance_thresholds[str(int(threshold * 100))] = d

    print(f"{threshold * 100:.0f}% variance: "
          f"{d} principal components")


# ==========================================
# 6. Visualize mean image
# ==========================================

plt.figure(figsize=(4, 4))
plt.imshow(mean_image.reshape(28, 28, 3))
plt.title("Mean Blood Cell Image")
plt.axis("off")
plt.tight_layout()
plt.savefig("results/mean_image.png", dpi=300)
plt.close()


# ==========================================
# 7. Visualize first 10 principal components
# ==========================================

fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for i, ax in enumerate(axes.flat):

    component = eigenvectors[:, i].reshape(28, 28, 3)

    # Rescale component for visualization
    component = (component - component.min()) / (
        component.max() - component.min() + 1e-12
    )

    ax.imshow(component)
    ax.set_title(f"PC {i + 1}")
    ax.axis("off")

plt.tight_layout()
plt.savefig("results/principal_components.png", dpi=300)
plt.close()


# ==========================================
# 8. Eigenvalue distribution
# ==========================================

plt.figure(figsize=(8, 5))
plt.plot(np.arange(1, p + 1), eigenvalues)
plt.xlabel("Principal Component")
plt.ylabel("Eigenvalue")
plt.title("Eigenvalue Distribution")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/eigenvalues.png", dpi=300)
plt.close()


# ==========================================
# 9. Cumulative explained variance
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    np.arange(1, p + 1),
    cumulative_variance * 100
)

for threshold in [90, 95, 99]:
    plt.axhline(threshold, linestyle="--",
                label=f"{threshold}%")

plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance (%)")
plt.title("Cumulative Explained Variance")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/explained_variance.png", dpi=300)
plt.close()


# ==========================================
# 10. Project into two-dimensional space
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
plt.title("BloodMNIST: 2D PCA Projection")
plt.legend()
plt.tight_layout()
plt.savefig("results/pca_2d_projection.png", dpi=300)
plt.close()


# ==========================================
# 11. Image reconstruction
# ==========================================

dimensions = [5, 10, 20, 50, 100, 200, 500]

# Select one test image from each class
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

        # Projection
        z = P_d.T @ centered

        # Reconstruction
        reconstructed = P_d @ z + mean_image.flatten()

        reconstructed = np.clip(reconstructed, 0, 1)

        axes[i, j + 1].imshow(
            reconstructed.reshape(28, 28, 3)
        )

        axes[i, j + 1].set_title(f"d = {d}")
        axes[i, j + 1].axis("off")

plt.tight_layout()
plt.savefig("results/reconstruction.png", dpi=300)
plt.close()


# ==========================================
# 12. Reconstruction error
# ==========================================

reconstruction_errors = []
experiment_results = []

for d in dimensions:

    P_d = eigenvectors[:, :d]

    # Project the test dataset
    Z = P_d.T @ X_test_centered

    # Reconstruct the test dataset
    X_reconstructed = P_d @ Z + mean_image

    # MSE computed without clipping
    mse = float(np.mean((X_test - X_reconstructed) ** 2))

    reconstruction_errors.append(mse)

    compression = (1 - d / p) * 100

    retained_variance = float(cumulative_variance[d - 1] * 100)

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
plt.title("PCA Reconstruction Error")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/reconstruction_error.png", dpi=300)
plt.close()


# ==========================================
# 13. Save PCA parameters
# ==========================================

np.savez(
    "results/pca_model.npz",
    mean=mean_image,
    eigenvalues=eigenvalues,
    eigenvectors=eigenvectors,
    explained_variance=explained_variance,
    cumulative_variance=cumulative_variance
)


# ==========================================
# 14. Save experimental results as JSON
# ==========================================

summary = {
    "method": "PCA-Eigen",
    "dataset": "BloodMNIST",
    "training_samples": int(N),
    "test_samples": int(X_test.shape[1]),
    "original_dimensions": int(p),
    "computation_time_seconds": float(pca_time),
    "variance_thresholds": variance_thresholds,
    "reconstruction_results": experiment_results
}

with open("results/summary.json", "w") as f:
    json.dump(summary, f, indent=4)


print("\nPCA experiment completed.")
print("All results saved in results/")
