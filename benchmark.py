"""
Experiment 3: computational efficiency of the dimensionality reduction methods.

Each method is refitted in a fresh Python process so that time and memory
are measured under identical conditions:

    * same machine, same number of CPU threads for every method
      (BLAS/LAPACK and joblib are both limited to N_THREADS)
    * same data loading and preprocessing as the original scripts
    * same hyperparameters as pca_eigen.py, pca_svd.py, pca_kernel.py, ica.py

Measured for each method (and each d where the fit depends on d):

    fit_time_seconds           time to fit the model on the training set
    fit_peak_memory_mb         extra peak memory (RSS) used by fitting,
                               above what the loaded dataset already uses
    transform_time_seconds     time to reduce the 3,421 test images
    transform_ms_per_sample    the same, per image

Output: results_comparison/efficiency.csv

Usage:
    python3 benchmark.py                 # all methods
    python3 benchmark.py --threads 4     # fix a different thread count
"""

import argparse
import csv
import json
import os
import platform
import resource
import subprocess
import sys
import time

OUT = "results_comparison"
DIMENSIONS = [5, 10, 20, 50, 100, 200, 500]


# ==========================================
# Worker: runs inside a fresh process
# ==========================================

def peak_rss_mb():
    """Peak resident memory of this process so far, in MB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports kilobytes
    return peak / 1024 ** 2 if sys.platform == "darwin" else peak / 1024


def worker(method, d, threads):
    import warnings

    import numpy as np
    from threadpoolctl import threadpool_limits

    data = np.load("data/bloodmnist.npz")
    X = data["train_images"].reshape(len(data["train_images"]), -1)
    X = X.astype(np.float64) / 255.0
    X_test = data["test_images"].reshape(len(data["test_images"]), -1)
    X_test = X_test.astype(np.float64) / 255.0
    N, p = X.shape

    rows = []

    with threadpool_limits(limits=threads):

        baseline = peak_rss_mb()

        if method in ("PCA-EVD", "PCA-SVD"):
            # Same layout as the original scripts: (features, samples)
            Xt = X.T
            start = time.perf_counter()
            mean = Xt.mean(axis=1, keepdims=True)
            Xc = Xt - mean
            if method == "PCA-EVD":
                C = (Xc @ Xc.T) / (N - 1)
                eigenvalues, eigenvectors = np.linalg.eigh(C)
                idx = np.argsort(eigenvalues)[::-1]
                P = eigenvectors[:, idx]
            else:
                U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
                P = U
            fit_time = time.perf_counter() - start
            fit_mem = peak_rss_mb() - baseline

            # One fit serves every d; transformation cost depends on d
            for dd in DIMENSIONS:
                P_d = P[:, :dd]
                start = time.perf_counter()
                Z = (X_test - mean.T) @ P_d
                t = time.perf_counter() - start
                rows.append((dd, fit_time, fit_mem, t))

        elif method == "Kernel PCA":
            from sklearn.decomposition import KernelPCA

            kpca = KernelPCA(
                n_components=max(DIMENSIONS),
                kernel="rbf",
                gamma=1.0 / p,
                eigen_solver="arpack",
                fit_inverse_transform=False,
                random_state=42,
                n_jobs=threads,
            )
            start = time.perf_counter()
            kpca.fit(X)
            fit_time = time.perf_counter() - start
            fit_mem = peak_rss_mb() - baseline

            # Transformation is dominated by the test-vs-train kernel,
            # which does not depend on d: measure once, report for all d.
            start = time.perf_counter()
            Z = kpca.transform(X_test)
            t = time.perf_counter() - start
            for dd in DIMENSIONS:
                rows.append((dd, fit_time, fit_mem, t))

        elif method == "ICA":
            from sklearn.decomposition import FastICA

            ica = FastICA(
                n_components=d,
                algorithm="parallel",
                whiten="unit-variance",
                whiten_solver="eigh",
                fun="logcosh",
                max_iter=1000,
                tol=1e-4,
                random_state=42,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                start = time.perf_counter()
                ica.fit(X)
                fit_time = time.perf_counter() - start
            fit_mem = peak_rss_mb() - baseline

            start = time.perf_counter()
            Z = ica.transform(X_test)
            t = time.perf_counter() - start
            rows.append((d, fit_time, fit_mem, t))

        else:
            raise ValueError(method)

    n_test = X_test.shape[0]
    print(json.dumps([
        {
            "method": method,
            "components": dd,
            "fit_time_seconds": ft,
            "fit_peak_memory_mb": fm,
            "transform_time_seconds": tt,
            "transform_ms_per_sample": tt / n_test * 1000,
            "threads": threads,
        }
        for dd, ft, fm, tt in rows
    ]))


# ==========================================
# Parent: launches one fresh process per fit
# ==========================================

def run_job(method, d, threads):
    # Limit threads before numpy is imported in the child
    env = dict(os.environ)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = str(threads)

    label = method if d is None else f"{method} d={d}"
    print(f"Running {label} ...", flush=True)
    start = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, __file__, "--worker", method,
         "--d", str(d or 0), "--threads", str(threads)],
        capture_output=True, text=True, env=env,
    )
    if proc.returncode != 0:
        print(proc.stderr)
        raise RuntimeError(f"{label} failed")
    rows = json.loads(proc.stdout.strip().splitlines()[-1])
    r = rows[0]
    print(f"  fit {r['fit_time_seconds']:.1f}s | "
          f"peak memory +{r['fit_peak_memory_mb']:.0f} MB | "
          f"wall {time.perf_counter() - start:.1f}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--d", type=int, default=0)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--methods", nargs="+", metavar="METHOD",
                    choices=["PCA-EVD", "PCA-SVD", "Kernel PCA", "ICA"],
                    help="re-measure only these methods and replace their "
                         "rows in an existing efficiency.csv")
    args = ap.parse_args()

    if args.worker:
        worker(args.worker, args.d, args.threads)
        return

    os.makedirs(OUT, exist_ok=True)
    print(f"Machine: {platform.machine()} | {os.cpu_count()} CPUs | "
          f"using {args.threads} threads for every method\n")

    methods = args.methods or ["PCA-EVD", "PCA-SVD", "Kernel PCA", "ICA"]

    # Keep the rows of methods that are not being re-measured
    results = []
    path = f"{OUT}/efficiency.csv"
    if args.methods and os.path.exists(path):
        with open(path) as f:
            results = [r for r in csv.DictReader(f)
                       if r["method"] not in methods]

    for method in methods:
        if method == "ICA":
            for d in DIMENSIONS:
                results += run_job("ICA", d, args.threads)
        else:
            results += run_job(method, None, args.threads)

    order = ["PCA-EVD", "PCA-SVD", "Kernel PCA", "ICA"]
    results.sort(key=lambda r: (order.index(r["method"]),
                                int(r["components"])))

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

    print(f"\nSaved {OUT}/efficiency.csv")


if __name__ == "__main__":
    main()
