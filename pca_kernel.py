
import numpy as np
import matplotlib.pyplot as plt
import os
import time
import json

from sklearn.decomposition import KernelPCA

os.makedirs("results_kpca", exist_ok=True)


# ==========================================
# 1. Load dataset
# ==========================================

data = np.load("data/bloodmnist.npz")

train_images = data["train_images"]
train_labels = data["train_labels"].flatten()

test_images = data["test_images"]
test_labels = data["test_labels"].flatten()

# sklearn uses (samples, features)

X = train_images.reshape(len(train_images), -1)
X = X.astype(np.float64) / 255.0

X_test = test_images.reshape(len(test_images), -1)
X_test = X_test.astype(np.float64) / 255.0

N, p = X.shape

print("Training images:", train_images.shape)
print("Testing images:", test_images.shape)
print("Data matrix shape:", X.shape)
print("Number of features:", p)
print("Number of samples:", N)
print("Kernel matrix shape:", (N, N))


# ==========================================
# 2. Kernel PCA parameters
# ==========================================

dimensions = [5, 10, 20, 50, 100, 200, 500]

max_components = max(dimensions)

gamma = 1.0 / p
alpha = 1e-3

print("Kernel: RBF")
print("Gamma:", gamma)
print("Alpha:", alpha)


# ==========================================
# 3. Fit Kernel PCA
# ==========================================

kpca = KernelPCA(
    n_components=max_components,
    kernel="rbf",
    gamma=gamma,
    eigen_solver="arpack",
    fit_inverse_transform=False,
    random_state=42,
    n_jobs=-1
)

start = time.perf_counter()

kpca.fit(X)

kpca_time = time.perf_counter() - start

print("Kernel PCA computation time:", kpca_time)

eigenvalues = kpca.eigenvalues_
eigenvectors = kpca.eigenvectors_

print("Eigenvalues shape:", eigenvalues.shape)
print("Eigenvectors shape:", eigenvectors.shape)


# ==========================================
# 4. Project training and test datasets
# ==========================================

Z_train = kpca.transform(X)
Z_test = kpca.transform(X_test)

print("Projected training shape:", Z_train.shape)
print("Projected test shape:", Z_test.shape)


# ==========================================
# 5. Calculate total kernel variance
# ==========================================

# For the RBF kernel:
# trace(K) = N
#
# trace(K_centered) =
# N - sum(K) / N

from sklearn.metrics.pairwise import rbf_kernel

kernel_sum = 0.0
batch_size = 256

for start_idx in range(0, N, batch_size):

    end_idx = min(start_idx + batch_size, N)

    K_batch = rbf_kernel(
        X[start_idx:end_idx],
        X,
        gamma=gamma
    )

    kernel_sum += K_batch.sum()

total_kernel_variance = N - kernel_sum / N

explained_variance = (
    eigenvalues / total_kernel_variance
)

cumulative_variance = np.cumsum(explained_variance)

variance_thresholds = {}

for threshold in [0.90, 0.95, 0.99]:

    key = str(int(threshold * 100))

    if cumulative_variance[-1] >= threshold:

        d = int(
            np.searchsorted(
                cumulative_variance,
                threshold
            ) + 1
        )

        variance_thresholds[key] = d

        print(
            f"{threshold * 100:.0f}% kernel variance: "
            f"{d} components"
        )

    else:

        variance_thresholds[key] = None

        print(
            f"{threshold * 100:.0f}% kernel variance: "
            f"more than {max_components} components"
        )


# ==========================================
# 6. Eigenvalue distribution
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    np.arange(1, len(eigenvalues) + 1),
    eigenvalues
)

plt.xlabel("Principal Component")
plt.ylabel("Kernel Eigenvalue")
plt.title("Kernel PCA: Eigenvalue Distribution")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results_kpca/eigenvalues.png",
    dpi=300
)

plt.close()


# ==========================================
# 7. Cumulative explained kernel variance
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
plt.ylabel("Cumulative Kernel Variance (%)")
plt.title("Kernel PCA: Cumulative Kernel Variance")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results_kpca/explained_variance.png",
    dpi=300
)

plt.close()


# ==========================================
# 8. Two-dimensional projection
# ==========================================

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
        Z_test[mask, 0],
        Z_test[mask, 1],
        s=8,
        alpha=0.5,
        label=class_names[c]
    )

plt.xlabel("Kernel Principal Component 1")
plt.ylabel("Kernel Principal Component 2")
plt.title("BloodMNIST: Kernel PCA 2D Projection")
plt.legend()
plt.tight_layout()

plt.savefig(
    "results_kpca/pca_2d_projection.png",
    dpi=300
)

plt.close()


# ==========================================
# 9. Image reconstruction
# ==========================================

# Learn an approximate inverse mapping separately
# for each reduced feature dimension.
#
# Kernel ridge regression is used as the
# reconstruction method.

from sklearn.kernel_ridge import KernelRidge

reconstruction_errors = []
experiment_results = []

sample_indices = [
    np.where(test_labels == c)[0][0]
    for c in range(8)
]

fig, axes = plt.subplots(
    8,
    len(dimensions) + 1,
    figsize=(16, 14)
)

for i, sample_idx in enumerate(sample_indices):

    axes[i, 0].imshow(
        X_test[sample_idx].reshape(28, 28, 3)
    )

    axes[i, 0].set_title("Original")
    axes[i, 0].set_ylabel(class_names[i])
    axes[i, 0].set_xticks([])
    axes[i, 0].set_yticks([])


# Use a fixed training subset for the inverse
# mapping to reduce computational requirements.

rng = np.random.default_rng(42)

inverse_train_size = min(3000, N)

inverse_indices = rng.choice(
    N,
    size=inverse_train_size,
    replace=False
)

for j, d in enumerate(dimensions):

    print(f"\nReconstructing with {d} components...")

    start = time.perf_counter()

    decoder = KernelRidge(
        alpha=alpha,
        kernel="rbf",
        gamma=gamma
    )

    decoder.fit(
        Z_train[inverse_indices, :d],
        X[inverse_indices]
    )

    X_reconstructed = decoder.predict(
        Z_test[:, :d]
    )

    reconstruction_time = (
        time.perf_counter() - start
    )

    # MSE without clipping, same as PCA-EVD/SVD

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
        "explained_kernel_variance_percent": retained_variance,
        "decoder_time_seconds": reconstruction_time
    })

    print(
        f"Components: {d:4d} | "
        f"MSE: {mse:.6f} | "
        f"Dimensionality reduction: {compression:.2f}% | "
        f"Kernel variance retained: {retained_variance:.2f}%"
    )

    for i, sample_idx in enumerate(sample_indices):

        reconstructed = np.clip(
            X_reconstructed[sample_idx],
            0,
            1
        )

        axes[i, j + 1].imshow(
            reconstructed.reshape(28, 28, 3)
        )

        axes[i, j + 1].set_title(f"d = {d}")
        axes[i, j + 1].axis("off")

    del decoder
    del X_reconstructed

plt.tight_layout()

plt.savefig(
    "results_kpca/reconstruction.png",
    dpi=300
)

plt.close()


# ==========================================
# 10. Reconstruction error plot
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    dimensions,
    reconstruction_errors,
    marker="o"
)

plt.xlabel("Number of Principal Components")
plt.ylabel("Mean Squared Reconstruction Error")
plt.title("Kernel PCA: Reconstruction Error")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results_kpca/reconstruction_error.png",
    dpi=300
)

plt.close()


# ==========================================
# 11. Save reduced features
# ==========================================

np.savez(
    "results_kpca/pca_features.npz",
    Z_train=Z_train,
    Z_test=Z_test,
    train_labels=train_labels,
    test_labels=test_labels,
    eigenvalues=eigenvalues,
    explained_variance=explained_variance,
    cumulative_variance=cumulative_variance
)


# ==========================================
# 12. Save trained Kernel PCA model
# ==========================================

import pickle

with open("results_kpca/kpca_model.pkl", "wb") as f:
    pickle.dump(kpca, f)


# ==========================================
# 13. Save experimental summary
# ==========================================

summary = {
    "method": "Kernel PCA",
    "dataset": "BloodMNIST",
    "kernel": "rbf",
    "gamma": gamma,
    "alpha": alpha,
    "training_samples": int(N),
    "test_samples": int(X_test.shape[0]),
    "original_dimensions": int(p),
    "max_components": max_components,
    "computation_time_seconds": float(kpca_time),
    "inverse_training_samples": inverse_train_size,
    "variance_thresholds": variance_thresholds,
    "reconstruction_results": experiment_results
}

with open("results_kpca/summary.json", "w") as f:

    json.dump(summary, f, indent=4)


print("\nKernel PCA experiment completed.")
print("All results saved in results_kpca/")
