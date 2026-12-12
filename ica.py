
import numpy as np
import matplotlib.pyplot as plt
import os
import time
import json
import joblib
import warnings

from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning
from scipy.stats import kurtosis

os.makedirs("results_ica", exist_ok=True)
os.makedirs("results_ica/models", exist_ok=True)
os.makedirs("results_ica/features", exist_ok=True)


# ==========================================
# 1. Load dataset
# ==========================================

data = np.load("data/bloodmnist.npz")

train_images = data["train_images"]
train_labels = data["train_labels"].flatten()

val_images = data["val_images"]
val_labels = data["val_labels"].flatten()

test_images = data["test_images"]
test_labels = data["test_labels"].flatten()

X = train_images.reshape(len(train_images), -1)
X = X.astype(np.float64) / 255.0

X_val = val_images.reshape(len(val_images), -1)
X_val = X_val.astype(np.float64) / 255.0

X_test = test_images.reshape(len(test_images), -1)
X_test = X_test.astype(np.float64) / 255.0

N, p = X.shape

print("Training images:", train_images.shape)
print("Validation images:", val_images.shape)
print("Testing images:", test_images.shape)
print("Data matrix shape:", X.shape)
print("Number of features:", p)
print("Number of samples:", N)


# ==========================================
# 2. ICA parameters
# ==========================================

dimensions = [5, 10, 20, 50, 100, 200, 500]

max_iter = 1000
tol = 1e-4
random_state = 42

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

reconstruction_errors = []
computation_times = []
experiment_results = []

mean_image = X.mean(axis=0)


# ==========================================
# 3. Visualize mean image
# ==========================================

plt.figure(figsize=(4, 4))
plt.imshow(mean_image.reshape(28, 28, 3))
plt.title("Mean Blood Cell Image")
plt.axis("off")
plt.tight_layout()

plt.savefig(
    "results_ica/mean_image.png",
    dpi=300
)

plt.close()


# ==========================================
# 4. Prepare reconstruction figure
# ==========================================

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


# ==========================================
# 5. Fit ICA for each feature dimension
# ==========================================

for j, d in enumerate(dimensions):

    print("\n" + "=" * 60)
    print(f"Running ICA with {d} components")
    print("=" * 60)

    ica = FastICA(
        n_components=d,
        algorithm="parallel",
        whiten="unit-variance",
        whiten_solver="eigh",
        fun="logcosh",
        max_iter=max_iter,
        tol=tol,
        random_state=random_state
    )

    # --------------------------------------
    # Fit ICA and check convergence
    # --------------------------------------

    start = time.perf_counter()

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter(
            "always",
            ConvergenceWarning
        )

        ica.fit(X)

        converged = not any(
            issubclass(w.category, ConvergenceWarning)
            for w in caught
        )

    ica_time = time.perf_counter() - start

    computation_times.append(ica_time)

    print("ICA computation time:", ica_time)
    print("Number of iterations:", ica.n_iter_)
    print("Converged:", converged)

    if not converged:
        print(
            "WARNING: ICA did not converge. "
            "Results should be interpreted with caution."
        )


    # --------------------------------------
    # Project training, validation and test
    # datasets into ICA space
    # --------------------------------------

    start = time.perf_counter()

    Z_train = ica.transform(X)
    Z_val = ica.transform(X_val)
    Z_test = ica.transform(X_test)

    projection_time = time.perf_counter() - start

    print("Projected training shape:", Z_train.shape)
    print("Projected test shape:", Z_test.shape)


    # --------------------------------------
    # Mixing and unmixing matrices
    # --------------------------------------

    A = ica.mixing_
    W = ica.components_

    print("Mixing matrix shape:", A.shape)
    print("Unmixing matrix shape:", W.shape)


    # --------------------------------------
    # Reconstruct test images
    # --------------------------------------

    start = time.perf_counter()

    X_reconstructed = ica.inverse_transform(
        Z_test
    )

    reconstruction_time = (
        time.perf_counter() - start
    )


    # --------------------------------------
    # Calculate reconstruction MSE
    # --------------------------------------

    # No clipping before MSE calculation,
    # consistent with previous experiments.

    mse = float(
        np.mean(
            (X_test - X_reconstructed) ** 2
        )
    )

    reconstruction_errors.append(mse)

    reduction = (1 - d / p) * 100


    # --------------------------------------
    # Fraction of input variance reconstructed
    # --------------------------------------

    total_variance = np.sum(
        (X_test - mean_image) ** 2
    )

    residual_variance = np.sum(
        (X_test - X_reconstructed) ** 2
    )

    variance_reconstructed = float(
        1 - residual_variance / total_variance
    ) * 100


    # --------------------------------------
    # Measure non-Gaussianity using kurtosis
    # --------------------------------------

    component_kurtosis = kurtosis(
        Z_train,
        axis=0,
        fisher=True,
        bias=False
    )

    mean_absolute_kurtosis = float(
        np.mean(np.abs(component_kurtosis))
    )


    # --------------------------------------
    # Measure component correlations
    # --------------------------------------

    correlation_matrix = np.corrcoef(
        Z_train,
        rowvar=False
    )

    off_diagonal = correlation_matrix[
        ~np.eye(d, dtype=bool)
    ]

    mean_absolute_correlation = float(
        np.mean(np.abs(off_diagonal))
    )


    # --------------------------------------
    # Store experimental results
    # --------------------------------------

    experiment_results.append({
        "components": d,
        "mse": mse,
        "dimensionality_reduction_percent": reduction,
        "test_variance_reconstructed_percent":
            variance_reconstructed,
        "computation_time_seconds": ica_time,
        "projection_time_seconds": projection_time,
        "reconstruction_time_seconds":
            reconstruction_time,
        "iterations": int(ica.n_iter_),
        "converged": converged,
        "mean_absolute_kurtosis":
            mean_absolute_kurtosis,
        "mean_absolute_correlation":
            mean_absolute_correlation
    })

    print(
        f"Components: {d:4d} | "
        f"MSE: {mse:.6f} | "
        f"Dimensionality reduction: {reduction:.2f}%"
    )

    print(
        f"Test variance reconstructed: "
        f"{variance_reconstructed:.2f}%"
    )

    print(
        f"Mean absolute kurtosis: "
        f"{mean_absolute_kurtosis:.6f}"
    )

    print(
        f"Mean absolute correlation: "
        f"{mean_absolute_correlation:.6f}"
    )


    # --------------------------------------
    # Add reconstructed images to figure
    # --------------------------------------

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


    # --------------------------------------
    # Save reduced features
    # --------------------------------------

    np.savez(
        f"results_ica/features/ica_{d}.npz",
        Z_train=Z_train,
        Z_val=Z_val,
        Z_test=Z_test,
        train_labels=train_labels,
        val_labels=val_labels,
        test_labels=test_labels,
        mixing_matrix=A,
        unmixing_matrix=W,
        mean=ica.mean_,
        kurtosis=component_kurtosis
    )


    # --------------------------------------
    # Save trained ICA model
    # --------------------------------------

    joblib.dump(
        ica,
        f"results_ica/models/ica_{d}.pkl"
    )


    # --------------------------------------
    # Visualize independent component patterns
    # using the 20-component ICA model
    # --------------------------------------

    if d == 20:

        fig_ic, axes_ic = plt.subplots(
            2, 5,
            figsize=(12, 5)
        )

        for i, ax in enumerate(axes_ic.flat):

            component = A[:, i].reshape(28, 28, 3)

            component = (
                (component - component.min()) /
                (
                    component.max()
                    - component.min()
                    + 1e-12
                )
            )

            ax.imshow(component)
            ax.set_title(f"IC {i + 1}")
            ax.axis("off")

        fig_ic.tight_layout()

        fig_ic.savefig(
            "results_ica/independent_components.png",
            dpi=300
        )

        plt.close(fig_ic)


        # ----------------------------------
        # Kurtosis distribution
        # ----------------------------------

        fig_k, ax_k = plt.subplots(figsize=(8, 5))

        ax_k.bar(
            np.arange(1, d + 1),
            component_kurtosis
        )

        ax_k.set_xlabel("Independent Component")
        ax_k.set_ylabel("Excess Kurtosis")
        ax_k.set_title("ICA Component Kurtosis")
        ax_k.grid(alpha=0.3)

        fig_k.tight_layout()

        fig_k.savefig(
            "results_ica/kurtosis.png",
            dpi=300
        )

        plt.close(fig_k)


    # --------------------------------------
    # Save summary after each dimension
    # --------------------------------------

    summary = {
        "method": "FastICA",
        "dataset": "BloodMNIST",
        "training_samples": int(N),
        "validation_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "original_dimensions": int(p),
        "algorithm": "parallel",
        "whitening": "unit-variance",
        "whiten_solver": "eigh",
        "nonlinearity": "logcosh",
        "random_state": random_state,
        "max_iter": max_iter,
        "tolerance": tol,
        "total_computation_time_seconds":
            sum(computation_times),
        "reconstruction_results": experiment_results
    }

    with open("results_ica/summary.json", "w") as f:
        json.dump(summary, f, indent=4)


    # Free memory before next experiment

    del ica
    del Z_train, Z_val, Z_test
    del X_reconstructed


# ==========================================
# 6. Save reconstruction figure
# ==========================================

fig.tight_layout()

fig.savefig(
    "results_ica/reconstruction.png",
    dpi=300
)

plt.close(fig)


# ==========================================
# 7. Reconstruction error plot
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    dimensions,
    reconstruction_errors,
    marker="o"
)

plt.xlabel("Number of Independent Components")
plt.ylabel("Mean Squared Reconstruction Error")
plt.title("ICA: Reconstruction Error")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results_ica/reconstruction_error.png",
    dpi=300
)

plt.close()


# ==========================================
# 8. Computation time plot
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    dimensions,
    computation_times,
    marker="o"
)

plt.xlabel("Number of Independent Components")
plt.ylabel("Computation Time (seconds)")
plt.title("ICA: Computation Time")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results_ica/computation_time.png",
    dpi=300
)

plt.close()


# ==========================================
# 9. Reconstructed input variance
# ==========================================

retained_variance = [
    result["test_variance_reconstructed_percent"]
    for result in experiment_results
]

plt.figure(figsize=(8, 5))

plt.plot(
    dimensions,
    retained_variance,
    marker="o"
)

plt.xlabel("Number of Independent Components")
plt.ylabel("Test Variance Reconstructed (%)")
plt.title("ICA: Reconstructed Input Variance")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results_ica/variance_reconstructed.png",
    dpi=300
)

plt.close()


# ==========================================
# 10. Two-dimensional ICA projection
# ==========================================

ica_2d = FastICA(
    n_components=2,
    algorithm="parallel",
    whiten="unit-variance",
    whiten_solver="eigh",
    fun="logcosh",
    max_iter=max_iter,
    tol=tol,
    random_state=random_state
)

ica_2d.fit(X)

Z2 = ica_2d.transform(X_test)

plt.figure(figsize=(10, 7))

for c in range(8):

    mask = test_labels == c

    plt.scatter(
        Z2[mask, 0],
        Z2[mask, 1],
        s=8,
        alpha=0.5,
        label=class_names[c]
    )

plt.xlabel("Independent Component 1")
plt.ylabel("Independent Component 2")
plt.title("BloodMNIST: 2D ICA Projection")
plt.legend()
plt.tight_layout()

plt.savefig(
    "results_ica/ica_2d_projection.png",
    dpi=300
)

plt.close()


# ==========================================
# 11. Final summary
# ==========================================

print("\n" + "=" * 60)
print("ICA EXPERIMENT SUMMARY")
print("=" * 60)

for result in experiment_results:

    print(
        f"Components: {result['components']:4d} | "
        f"MSE: {result['mse']:.6f} | "
        f"Time: {result['computation_time_seconds']:.2f}s | "
        f"Iterations: {result['iterations']} | "
        f"Converged: {result['converged']}"
    )

print(
    f"\nTotal ICA fitting time: "
    f"{sum(computation_times):.2f} seconds"
)

print("\nICA experiment completed.")
print("All results saved in results_ica/")
