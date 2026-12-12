"""
Compare dimensionality reduction methods on BloodMNIST.

Methods (results produced by the existing scripts):
    PCA-EVD     pca_eigen.py   -> results/
    PCA-SVD     pca_svd.py     -> results_svd/
    Kernel PCA  pca_kernel.py  -> results_kpca/
    ICA         ica.py         -> results_ica/

Experiment 1: reconstruction
    - reconstruction MSE vs number of components d
    - test variance reconstructed (same definition for every method)
    - each method's own explained-variance measure

Experiment 2: classification on the reduced features
    - classifiers: indicator regression, polynomial regression, LDA, QDA,
      K-means, KNN
    - accuracy and macro F1 on validation and test, train/predict time
    - raw pixels (no reduction) as a baseline, where feasible
    - the best d per method is chosen on VALIDATION, reported on TEST

Experiment 3: computational efficiency
    - reads results_comparison/efficiency.csv written by benchmark.py
      (fit time, peak memory, transformation time, all methods measured
      under the same conditions)

Everything is written to results_comparison/.
"""

import csv
import json
import os
import pickle
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore")

OUT = "results_comparison"
os.makedirs(OUT, exist_ok=True)

DIMENSIONS = [5, 10, 20, 50, 100, 200, 500]
METHODS = ["PCA-EVD", "PCA-SVD", "Kernel PCA", "ICA"]

# Fixed colour per method. PCA-EVD and PCA-SVD are the same method with two
# solvers: same hue, told apart by marker and line style.
STYLE = {
    "PCA-EVD":    {"color": "#257de0", "marker": "o", "ls": "-"},
    "PCA-SVD":    {"color": "#257de0", "marker": "x", "ls": "--"},
    "Kernel PCA": {"color": "#f47230", "marker": "s", "ls": "-"},
    "ICA":        {"color": "#00b894", "marker": "^", "ls": "-"},
}
BASELINE_COLOR = "#666666"
NOTE_COLOR = "#666666"


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def style_d_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(DIMENSIONS)
    ax.set_xticklabels([str(d) for d in DIMENSIONS])
    ax.minorticks_off()
    ax.set_xlabel("Number of components (d)")
    ax.grid(alpha=0.3)


def plot_method(ax, method, xs, ys, **kw):
    st = STYLE[method]
    ax.plot(xs, ys, color=st["color"], marker=st["marker"], ls=st["ls"],
            lw=2, ms=7, label=method, **kw)


# ==========================================
# Load data
# ==========================================

data = np.load("data/bloodmnist.npz")


def flat(images):
    return images.reshape(len(images), -1).astype(np.float64) / 255.0


X_train = flat(data["train_images"])
X_val = flat(data["val_images"])
X_test = flat(data["test_images"])

y_train = data["train_labels"].flatten()
y_val = data["val_labels"].flatten()
y_test = data["test_labels"].flatten()

n_test, p = X_test.shape

summaries = {
    "PCA-EVD": load_json("results/summary.json"),
    "PCA-SVD": load_json("results_svd/summary.json"),
    "Kernel PCA": load_json("results_kpca/summary.json"),
    "ICA": load_json("results_ica/summary.json"),
}

recon = {
    m: {r["components"]: r for r in s["reconstruction_results"]}
    for m, s in summaries.items()
}


# ==========================================================
# EXPERIMENT 1: Reconstruction
# ==========================================================

print("=" * 60)
print("Experiment 1: reconstruction")
print("=" * 60)

# Test variance reconstructed, with the same definition for every method:
#   1 - sum ||x - x_hat||^2 / sum ||x - mean_train||^2   (test set)
# The numerator equals MSE * n_test * p, so it follows from the saved MSE.
train_mean = X_train.mean(axis=0)
total_ss = float(np.sum((X_test - train_mean) ** 2))


def variance_reconstructed(mse):
    return (1 - mse * n_test * p / total_ss) * 100


def native_variance(method, d):
    r = recon[method][d]
    if method == "Kernel PCA":
        return r["explained_kernel_variance_percent"]
    if method == "ICA":
        return None  # ICA components are not ordered by variance
    return r["explained_variance_percent"]


exp1_rows = []
for d in DIMENSIONS:
    for m in METHODS:
        mse = recon[m][d]["mse"]
        exp1_rows.append({
            "method": m,
            "components": d,
            "dimensionality_reduction_percent": (1 - d / p) * 100,
            "mse": mse,
            "test_variance_reconstructed_percent": variance_reconstructed(mse),
            "native_explained_variance_percent": native_variance(m, d),
        })

save_csv(f"{OUT}/exp1_reconstruction.csv", exp1_rows)


def exp1(m, d, key):
    for r in exp1_rows:
        if r["method"] == m and r["components"] == d:
            return r[key]


# Sanity check: ICA saved its own test variance reconstructed with the same
# definition, so the two must agree.
ica_saved = recon["ICA"][5]["test_variance_reconstructed_percent"]
assert abs(exp1("ICA", 5, "test_variance_reconstructed_percent")
           - ica_saved) < 1e-6, "variance definition mismatch"

for d in DIMENSIONS:
    print(f"d={d:3d} | " + " | ".join(
        f"{m} MSE {exp1(m, d, 'mse'):.6f}" for m in METHODS))

# Figure 1: reconstruction MSE vs d
fig, ax = plt.subplots(figsize=(8, 5))
for m in METHODS:
    plot_method(ax, m, DIMENSIONS, [exp1(m, d, "mse") for d in DIMENSIONS])
ax.set_yscale("log")
style_d_axis(ax)
ax.set_ylabel("Test reconstruction MSE (log scale)")
ax.set_title("Fig. 1: Reconstruction MSE by number of components")
ax.legend()
fig.text(0.01, 0.01,
         "PCA-EVD, PCA-SVD and ICA overlap (identical MSE). "
         "Kernel PCA reconstructs with a learned approximate decoder.",
         fontsize=8, color=NOTE_COLOR)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(f"{OUT}/fig1_reconstruction_mse.png", dpi=300)
plt.close(fig)

# Figure 1b: test variance reconstructed vs d
fig, ax = plt.subplots(figsize=(8, 5))
for m in METHODS:
    plot_method(ax, m, DIMENSIONS,
                [exp1(m, d, "test_variance_reconstructed_percent")
                 for d in DIMENSIONS])
style_d_axis(ax)
ax.set_ylim(0, 100)
ax.set_ylabel("Test variance reconstructed (%)")
ax.set_title("Fig. 1b: Share of test-set variance reconstructed")
ax.legend(loc="lower right")
fig.text(0.01, 0.01,
         "Same definition for every method: 1 - residual / total, "
         "test set, around the training mean.",
         fontsize=8, color=NOTE_COLOR)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(f"{OUT}/fig1b_variance_reconstructed.png", dpi=300)
plt.close(fig)


# ==========================================================
# EXPERIMENT 2: Classification on reduced features
# ==========================================================

print("\n" + "=" * 60)
print("Experiment 2: classification")
print("=" * 60)


# ---------- Reduced features ----------

def pca_projector(model_path):
    m = np.load(model_path)
    mean = m["mean"].reshape(1, -1)
    P = m["eigenvectors"][:, :max(DIMENSIONS)]
    Z = {s: (X - mean) @ P for s, X in
         (("train", X_train), ("val", X_val), ("test", X_test))}
    return lambda d: {s: z[:, :d] for s, z in Z.items()}


def kpca_projector():
    f = np.load("results_kpca/pca_features.npz")
    with open("results_kpca/kpca_model.pkl", "rb") as fh:
        kpca = pickle.load(fh)
    # Validation features were not saved by pca_kernel.py: compute them
    Z = {"train": f["Z_train"], "val": kpca.transform(X_val),
         "test": f["Z_test"]}
    return lambda d: {s: z[:, :d] for s, z in Z.items()}


def ica_projector(d):
    f = np.load(f"results_ica/features/ica_{d}.npz")
    return {"train": f["Z_train"], "val": f["Z_val"], "test": f["Z_test"]}


features = {
    "PCA-EVD": pca_projector("results/pca_model.npz"),
    "PCA-SVD": pca_projector("results_svd/pca_model.npz"),
    "Kernel PCA": kpca_projector(),
    "ICA": ica_projector,
}


# ---------- Classifiers ----------

N_CLASSES = 8


class IndicatorRegression:
    """Least-squares regression on one-hot class indicators; argmax."""

    def __init__(self, model=None):
        self.model = model or LinearRegression()

    def fit(self, X, y):
        self.model.fit(X, np.eye(N_CLASSES)[y])
        return self

    def predict(self, X):
        return np.argmax(self.model.predict(X), axis=1)


def polynomial_regression():
    """Indicator regression on degree-2 polynomial features."""
    return IndicatorRegression(make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2),
        Ridge(alpha=1.0),
    ))


class KMeansClassifier:
    """K-means with 8 clusters; each cluster takes the majority training
    label of its members. Labels are used only for this mapping."""

    def fit(self, X, y):
        self.km = KMeans(n_clusters=N_CLASSES, n_init=10, random_state=42)
        clusters = self.km.fit_predict(X)
        self.mapping = np.array([
            np.bincount(y[clusters == c], minlength=N_CLASSES).argmax()
            if np.any(clusters == c) else 0
            for c in range(N_CLASSES)
        ])
        return self

    def predict(self, X):
        return self.mapping[self.km.predict(X)]


# Polynomial features grow as d^2 / 2: d = 100 -> 5,151 features,
# d = 200 -> 20,301, so stop at 100.
POLY_MAX_D = 100

CLASSIFIERS = {
    "Indicator regression": lambda: IndicatorRegression(),
    "Polynomial regression": polynomial_regression,
    "LDA": lambda: LinearDiscriminantAnalysis(),
    # Standardised so the regularisation acts on the same scale for every
    # method (QDA without regularisation is scale-invariant anyway)
    "QDA": lambda: make_pipeline(
        StandardScaler(), QuadraticDiscriminantAnalysis(reg_param=1e-3)),
    # Distance-based: features used in their native scale
    "K-means": lambda: KMeansClassifier(),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
}


def evaluate(make_clf, Z):
    clf = make_clf()
    start = time.perf_counter()
    clf.fit(Z["train"], y_train)
    train_time = time.perf_counter() - start

    pred_val = clf.predict(Z["val"])
    start = time.perf_counter()
    pred_test = clf.predict(Z["test"])
    predict_time = time.perf_counter() - start

    return {
        "val_accuracy": accuracy_score(y_val, pred_val),
        "val_macro_f1": f1_score(y_val, pred_val, average="macro"),
        "test_accuracy": accuracy_score(y_test, pred_test),
        "test_macro_f1": f1_score(y_test, pred_test, average="macro"),
        "train_seconds": train_time,
        "predict_test_seconds": predict_time,
    }


exp2_rows = []

# Baseline: raw pixels, no dimensionality reduction
raw = {"train": X_train, "val": X_val, "test": X_test}
for c_name, make_clf in CLASSIFIERS.items():
    if c_name == "Polynomial regression":
        continue  # ~2.8 million degree-2 features: not feasible
    r = evaluate(make_clf, raw)
    print(f"Raw pixels  | {c_name:21s} | test acc {r['test_accuracy']:.4f}",
          flush=True)
    exp2_rows.append({"method": "Raw pixels", "components": p,
                      "classifier": c_name, **r})

for m in METHODS:
    for d in DIMENSIONS:
        Z = features[m](d)
        for c_name, make_clf in CLASSIFIERS.items():
            if c_name == "Polynomial regression" and d > POLY_MAX_D:
                continue
            r = evaluate(make_clf, Z)
            exp2_rows.append({"method": m, "components": d,
                              "classifier": c_name, **r})
        accs = [f"{r['classifier'].split()[0]} {r['test_accuracy']:.3f}"
                for r in exp2_rows
                if r["method"] == m and r["components"] == d]
        print(f"{m:10s} d={d:3d} | " + " | ".join(accs), flush=True)

save_csv(f"{OUT}/exp2_classification.csv", exp2_rows)


def exp2(method, classifier):
    return sorted(
        (r for r in exp2_rows
         if r["method"] == method and r["classifier"] == classifier),
        key=lambda r: r["components"])


# Model selection on VALIDATION: highest val accuracy, then val macro F1,
# then the fewest components. The chosen setting is reported on TEST.
best_rows = []
for c_name in CLASSIFIERS:
    for m in METHODS:
        rows = exp2(m, c_name)
        best = max(rows, key=lambda r: (r["val_accuracy"], r["val_macro_f1"],
                                        -r["components"]))
        best_rows.append({
            "classifier": c_name,
            "method": m,
            "best_components_by_val": best["components"],
            "val_accuracy": best["val_accuracy"],
            "val_macro_f1": best["val_macro_f1"],
            "test_accuracy": best["test_accuracy"],
            "test_macro_f1": best["test_macro_f1"],
        })

save_csv(f"{OUT}/exp2_best_by_validation.csv", best_rows)


# Figures 2 and 3: one panel per classifier, four curves + baseline
def classification_grid(metric, label, fig_title, filename):
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), sharey=True)
    for ax, c_name in zip(axes.flat, CLASSIFIERS):
        for m in METHODS:
            rows = exp2(m, c_name)
            plot_method(ax, m, [r["components"] for r in rows],
                        [r[metric] * 100 for r in rows])
        base = [r for r in exp2_rows
                if r["method"] == "Raw pixels" and r["classifier"] == c_name]
        if base:
            b = base[0][metric] * 100
            ax.axhline(b, color=BASELINE_COLOR, ls=":", lw=1.5)
            ax.annotate(f"raw pixels {b:.1f}%", xy=(1, b),
                        xycoords=("axes fraction", "data"),
                        xytext=(-4, 4), textcoords="offset points",
                        ha="right", va="bottom", fontsize=9,
                        color=BASELINE_COLOR)
        else:
            ax.text(0.02, 0.02, "No raw-pixel baseline (not feasible)",
                    transform=ax.transAxes, fontsize=9, color=NOTE_COLOR)
        style_d_axis(ax)
        ax.set_title(c_name)
    for ax in axes[:, 0]:
        ax.set_ylabel(label)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=BASELINE_COLOR, ls=":", lw=1.5))
    labels.append("Raw pixels (no reduction)")
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.955), fontsize=11)
    fig.suptitle(fig_title, fontsize=14)
    fig.text(0.01, 0.01,
             f"Test set, {n_test:,} images. Polynomial regression only up to "
             f"d = {POLY_MAX_D}. PCA-EVD and PCA-SVD overlap.",
             fontsize=9, color=NOTE_COLOR)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(f"{OUT}/{filename}", dpi=300)
    plt.close(fig)


classification_grid("test_accuracy", "Test accuracy (%)",
                    "Fig. 2: Classification accuracy by number of components",
                    "fig2_accuracy.png")
classification_grid("test_macro_f1", "Test macro F1 (%)",
                    "Fig. 3: Macro F1-score by number of components",
                    "fig3_macro_f1.png")


# ==========================================================
# EXPERIMENT 3: Computational efficiency
# ==========================================================

print("\n" + "=" * 60)
print("Experiment 3: computational efficiency")
print("=" * 60)

eff_path = f"{OUT}/efficiency.csv"
eff_rows = []

if not os.path.exists(eff_path):
    print(f"{eff_path} not found: run  python3 benchmark.py  first.")
else:
    with open(eff_path) as f:
        for r in csv.DictReader(f):
            r["components"] = int(r["components"])
            for k in ("fit_time_seconds", "fit_peak_memory_mb",
                      "transform_time_seconds", "transform_ms_per_sample"):
                r[k] = float(r[k])
            eff_rows.append(r)

    def eff(m):
        return sorted((r for r in eff_rows if r["method"] == m),
                      key=lambda r: r["components"])

    threads = eff_rows[0]["threads"]
    for m in METHODS:
        rows = eff(m)
        print(f"{m:10s} | fit {rows[-1]['fit_time_seconds']:8.1f}s at d=500"
              f" | peak memory +{max(r['fit_peak_memory_mb'] for r in rows):.0f}"
              f" MB")

    panels = [
        ("fit_time_seconds", "Fitting time (s, log scale)", True),
        ("fit_peak_memory_mb", "Extra peak memory while fitting (MB)", False),
        ("transform_ms_per_sample", "Transformation time per image "
                                    "(ms, log scale)", True),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (key, label, log) in zip(axes, panels):
        for m in METHODS:
            rows = eff(m)
            plot_method(ax, m, [r["components"] for r in rows],
                        [r[key] for r in rows])
        if log:
            ax.set_yscale("log")
        style_d_axis(ax)
        ax.set_ylabel(label)
        ax.legend(fontsize=8)
    axes[0].set_title("Fit")
    axes[1].set_title("Memory")
    axes[2].set_title("Transform (test set)")
    fig.suptitle(f"Computational efficiency (same machine, {threads} "
                 f"threads for every method)", fontsize=14)
    fig.text(0.01, 0.01,
             "PCA and Kernel PCA fit once for all d (flat lines); "
             "ICA fits separately for each d.",
             fontsize=9, color=NOTE_COLOR)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(f"{OUT}/exp3_efficiency.png", dpi=300)
    plt.close(fig)


# ==========================================================
# Report
# ==========================================================

def pct(x):
    return "n/a" if x is None else f"{x:.2f}"


L = ["# Dimensionality reduction comparison: BloodMNIST", "",
     f"Training {len(y_train):,} · validation {len(y_val):,} · "
     f"test {n_test:,} images · {p:,} original features "
     "(28 × 28 × 3).", ""]

# --- Experiment 1
L += ["## Experiment 1: Reconstruction", "",
      "### Reconstruction MSE (test set, lower is better)", "",
      "| d | Reduction | " + " | ".join(METHODS) + " |",
      "|---|---|" + "---|" * len(METHODS)]
for d in DIMENSIONS:
    L.append(f"| {d} | {(1 - d / p) * 100:.2f}% | "
             + " | ".join(f"{exp1(m, d, 'mse'):.6f}" for m in METHODS) + " |")

L += ["", "### Test variance reconstructed, % (same definition for all "
      "methods, higher is better)", "",
      "| d | " + " | ".join(METHODS) + " |",
      "|---|" + "---|" * len(METHODS)]
for d in DIMENSIONS:
    L.append(f"| {d} | " + " | ".join(
        pct(exp1(m, d, "test_variance_reconstructed_percent"))
        for m in METHODS) + " |")

L += ["", "### Each method's own explained variance, % (training set; "
      "not comparable across methods)", "",
      "| d | PCA-EVD | PCA-SVD | Kernel PCA (kernel space) |",
      "|---|---|---|---|"]
for d in DIMENSIONS:
    L.append(f"| {d} | " + " | ".join(
        pct(exp1(m, d, "native_explained_variance_percent"))
        for m in ["PCA-EVD", "PCA-SVD", "Kernel PCA"]) + " |")

# --- Experiment 2
L += ["", "## Experiment 2: Classification", "",
      "Test accuracy % (macro F1 %). Raw pixels = no dimensionality "
      "reduction.", ""]
for c_name in CLASSIFIERS:
    L += [f"### {c_name}", "",
          "| d | " + " | ".join(METHODS) + " |",
          "|---|" + "---|" * len(METHODS)]
    for d in DIMENSIONS:
        cells = []
        for m in METHODS:
            r = [x for x in exp2(m, c_name) if x["components"] == d]
            cells.append(f"{r[0]['test_accuracy'] * 100:.2f} "
                         f"({r[0]['test_macro_f1'] * 100:.2f})" if r else "—")
        L.append(f"| {d} | " + " | ".join(cells) + " |")
    base = [r for r in exp2_rows
            if r["method"] == "Raw pixels" and r["classifier"] == c_name]
    L.append(f"| raw ({p}) | " + (
        f"{base[0]['test_accuracy'] * 100:.2f} "
        f"({base[0]['test_macro_f1'] * 100:.2f})" if base
        else "not feasible") + " | | | |")
    L.append("")

L += ["### Best setting per method, chosen on validation", "",
      "| Classifier | Method | Best d (val) | Val acc | Test acc | "
      "Test macro F1 |",
      "|---|---|---|---|---|---|"]
for r in best_rows:
    L.append(f"| {r['classifier']} | {r['method']} | "
             f"{r['best_components_by_val']} | "
             f"{r['val_accuracy'] * 100:.2f} | "
             f"{r['test_accuracy'] * 100:.2f} | "
             f"{r['test_macro_f1'] * 100:.2f} |")

# --- Experiment 3
L += ["", "## Experiment 3: Computational efficiency", ""]
if eff_rows:
    L += [f"Measured by benchmark.py: every method refitted in a fresh "
          f"process on the same machine with {eff_rows[0]['threads']} "
          "threads.", "",
          "| Method | d | Fit time (s) | Extra peak memory (MB) | "
          "Transform, test set (s) | Transform per image (ms) |",
          "|---|---|---|---|---|---|"]
    for m in METHODS:
        for r in eff(m):
            L.append(f"| {m} | {r['components']} | "
                     f"{r['fit_time_seconds']:.2f} | "
                     f"{r['fit_peak_memory_mb']:.0f} | "
                     f"{r['transform_time_seconds']:.4f} | "
                     f"{r['transform_ms_per_sample']:.4f} |")
else:
    L.append("Not available: run `python3 benchmark.py`, then rerun this "
             "script.")

L += ["", "## Notes", "",
      "- PCA-EVD and PCA-SVD find the same subspace; their results match up "
      "to the sign of each component.",
      "- ICA (FastICA) whitens with PCA and then rotates inside that "
      "subspace, so its reconstruction equals PCA's.",
      "- Kernel PCA has no exact inverse: its reconstruction uses a kernel "
      "ridge decoder trained on 3,000 samples.",
      "- ICA did not converge for d = 5, 10 and 20 (1,000 iterations).",
      "- Scaling: indicator regression and LDA are scale-invariant; QDA and "
      "polynomial regression standardise features; KNN and K-means use "
      "native feature scales. ICA components have unit variance, so in "
      "distance-based classifiers every ICA component counts equally.",
      f"- Polynomial regression is degree 2 with ridge (alpha = 1), run up "
      f"to d = {POLY_MAX_D}. QDA uses reg_param = 1e-3. KNN uses k = 5. "
      "K-means uses 8 clusters, each labelled with its majority training "
      "class.",
      "- Single runs, no hyperparameter tuning: small differences "
      "(under 1 point) may not be meaningful."]

with open(f"{OUT}/comparison_report.md", "w") as f:
    f.write("\n".join(L) + "\n")

print(f"\nDone. Results saved in {OUT}/")
