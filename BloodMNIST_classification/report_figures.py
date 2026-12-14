"""Rebuild the report's two summary figures from the saved classification CSVs."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
data = root / "results_classification"
out = root / "figures"
out.mkdir(exist_ok=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 11, "savefig.dpi": 180})
val = pd.read_csv(data / "exp1_validation.csv")
fig, ax = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
for method, color, symbol in [("Indicator regression", "#336696", "o"), ("LDA", "#a54726", "s")]:
    rows = val[val.method == method].sort_values("k")
    ax.plot(rows.k, 100*rows.val_accuracy, marker=symbol, color=color, label=method)
ax.set_xscale("log")
ks = sorted(val.k.unique())
ax.set_xticks(ks, labels=ks)
ax.minorticks_off()
ax.set(xlabel="Number of PCA components (log scale)", ylabel="Validation accuracy (%)",
       ylim=(45,86), title="What did the validation set select?")
ax.grid(axis="y", alpha=.18)
ax.legend(frameon=False)
fig.savefig(out / "validation_accuracy.png")
plt.close(fig)

recall = pd.read_csv(data / "exp2_per_class.csv")
pivot = recall[recall.method == "LDA"].pivot(index="true_class",columns="input",values="recall_pct")
change = pivot[["pc100","pc500"]].subtract(pivot.raw, axis=0).sort_values("pc100")
fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
y = np.arange(len(change))
ax.barh(y-.18, change.pc100, height=.34, color="#a54726", label="100 PCs minus raw")
ax.barh(y+.18, change.pc500, height=.34, color="#336696", label="500 PCs minus raw")
ax.axvline(0, color="black", lw=.9)
ax.set_yticks(y, labels=change.index)
ax.invert_yaxis()
ax.grid(axis="x",alpha=.18)
ax.set(xlabel="Change in class recall (percentage points)",title="Which cell types gained or lost under compression?")
ax.legend(frameon=False, loc="lower left")
fig.savefig(out / "lda_recall_change.png")
plt.close(fig)
