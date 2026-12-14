# Project 4 · Blood-cell classification after dimensionality reduction

**Quantitative Foundations | Out-of-class project | BloodMNIST.** Can we replace the 2,352 pixel values in a blood-cell image with a smaller set of PCA scores and still identify its cell type? We tested this by giving the same two classifiers either the original pixels or the reduced representation. The images, labels, and test split stayed the same.

## Summary

| Question | Answer on the official BloodMNIST split |
|---|---|
| How much can we reduce the input? | Both classifiers selected **500 PCA scores** on validation: **78.74% fewer input features** per image than raw pixels. Of the tested sizes, this gave the highest validation accuracy for both. |
| Can the classifiers still identify the cells? | With 500 scores, LDA correctly identified **2,751 of 3,421** test images (**80.42%**), versus **2,678** with raw pixels (**78.28%**). Indicator regression gained 26 correct predictions, from **73.66% to 74.42%**. |
| Is retaining 90% of image variance enough? | Not for LDA in this experiment. **100 components retained 90.49% of training variance**, but test accuracy fell to **75.53%**. Monocytes and erythroblasts accounted for the largest losses. |

The distinction matters: reconstruction asks *how well can we reproduce the pixels?* Classification asks *did we keep what distinguishes one cell type from another?* A low reconstruction error does not guarantee the same class prediction.

## 0. Data and experimental setup

| Item | What we used and why |
|---|---|
| Data | [BloodMNIST](https://medmnist.com/), official **28 × 28 RGB** version. Each image has one of eight cell-type labels. The task is to identify new images of these same eight types; there is no “unknown cell” category. |
| Training | **11,959 images** to learn the average image, PCA directions, and classifier parameters. |
| Validation | **1,712 images** to choose the component count separately for each classifier. |
| Test | **3,421 images** for the comparison. We kept the official split and compared predictions on the **same images**, not different random samples. |
| Preprocessing | Flatten each image into 2,352 RGB values and divide by 255. For PCA, subtract the **training mean image** from training, validation, and test images alike. |
| Measures | **Accuracy:** fraction of all test images labeled correctly. **Class recall:** fraction of images of one true type labeled correctly. **Macro-F1:** average of the eight class F1 scores, so a frequent class does not automatically dominate. |

## 1. What information does PCA retain? · Lecture C2

PCA learns directions of variation across training images **without seeing the cell-type labels**. Let $x$ be a flattened image, $\mu$ the training mean, and $P_k$ the matrix whose columns are the first $k$ principal directions. The two operations from lecture are

$$
z_k=P_k^T(x-\mu), \qquad \hat{x}_k=\mu+P_k z_k.
$$

$z_k$ contains the **numbers the classifier receives**. The reconstruction $\hat{x}_k$ is an image we can display to understand the representation. We do not feed that reconstructed image into the PCA classifier.

| Representation | Features per image | Training variance retained | Test reconstruction MSE |
|---|---:|---:|---:|
| Raw RGB pixels | 2,352 | 100% | 0 (the original image) |
| First 100 PCs | 100 | 90.49% | 0.002025 |
| First 500 PCs | 500 | 99.50% | 0.000122 |

*Source: the group's [linear-PCA reconstruction results](results_classification/reconstruction_reference.csv). MSE is the mean squared difference between original and reconstructed pixel values on the 0–1 scale.*

**Reading the comparison.** Going from 100 to 500 components reduces pixel error substantially. But neither the variance nor the MSE uses a class label. To see whether the additional components matter for identification, we must measure classification directly.

## 2. How do we turn an image into a class label? · Lectures C3 and C4

**Indicator-response regression (C3).** Each training label becomes an eight-entry vector: one at the true class and zero elsewhere. We fit eight linear scores by least squares. In lecture notation, with one sample per column and an intercept included in $Z$, the objective is $\min_W\|WZ-Y\|_F^2$. At test time we choose the class with the largest score. For example, if the monocyte score is largest, the prediction is *monocyte*. The scores need not be probabilities.

**Linear discriminant analysis (C4).** LDA learns a mean feature vector for each class and a shared within-class covariance. A direction that varies widely within a class is less useful for distinguishing classes than a direction with consistent separation. LDA combines the class means, shared covariance, and training class frequencies into eight scores and chooses the largest. Both classifiers use the same inputs; they differ in how they turn those inputs into scores.

**How we chose $k$.** We tried **5, 10, 20, 50, 100, 200, and 500**. Highest validation accuracy wins; a tie is resolved by higher validation macro-F1, then smaller $k$. We did not choose $k$ by looking for the highest test accuracy.

![Validation accuracy for both classifiers across all seven candidate PCA dimensions](figures/validation_accuracy.png)

*Figure 1. Validation accuracy on the same 1,712 images.* For indication of scale, LDA reached **76.23%** with 100 components, **79.67%** with 200, and **81.19%** with 500. Indicator regression reached **68.69%, 74.07%, and 76.17%** at those sizes. Both selected 500. Because 500 was the largest candidate, we can call it the **best tested size**, not a universal optimum.

## 3. Test results: raw pixels versus PCA

| Classifier | Input | Correct / 3,421 | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|
| Indicator regression | Raw pixels | 2,520 | 73.66% | 70.14% |
| Indicator regression | 500 PCs | 2,546 | 74.42% | 70.10% |
| LDA | Raw pixels | 2,678 | 78.28% | 76.07% |
| LDA | 100 PCs, follow-up comparison | 2,584 | 75.53% | 71.83% |
| **LDA** | **500 PCs, validation-selected** | **2,751** | **80.42%** | **78.18%** |

**What changed for individual images?** Relative to raw-pixel LDA, 500-PC LDA corrected **237 previous errors** but introduced **164 new ones**. The difference, **73**, accounts for the overall gain. The model therefore performed better on this split without being better on every image.

Indicator regression tells a different story. Its overall accuracy improved, but its macro-F1 barely changed. In particular, it correctly classified **61 of 244 basophils** with 500 PCs, compared with **88 of 244** using raw pixels. Reporting accuracy alone would hide that loss.

## 4. Where does stronger compression hurt?

The 100-PC run answers a separate question: *what do we lose if we stop near 90% explained variance?* It is a diagnostic comparison, not a second round of model selection. The percentages below are **recall within each true class**, not overall accuracy.

| True cell type | Test images | Raw LDA | 100-PC LDA | 500-PC LDA | Net correct, 100 PCs minus raw |
|---|---:|---:|---:|---:|---:|
| Monocyte | 284 | 59.51% | 46.13% | 63.03% | −38 |
| Erythroblast | 311 | 76.21% | 66.24% | 76.53% | −31 |
| Immature granulocyte | 579 | 64.59% | 60.62% | 67.36% | −23 |
| Basophil | 244 | 57.79% | 51.23% | 60.66% | −16 |
| Lymphocyte | 243 | 74.49% | 70.78% | 76.13% | −9 |
| Platelet | 470 | 97.87% | 96.60% | 98.72% | −6 |
| Eosinophil | 624 | 89.26% | 90.54% | 90.38% | +8 |
| Neutrophil | 666 | 83.93% | 87.09% | 87.54% | +21 |

![Change in recall from raw-pixel LDA for each cell type at 100 and 500 components](figures/lda_recall_change.png)

*Figure 2. Zero means no change from raw-pixel LDA.* At 100 PCs, six classes lost a total of **123** correct classifications. The other two gained **29**, giving the net loss of **94**. At 500 PCs, recall exceeded the raw baseline for **all eight** classes.

**Which wrong labels became more common?** Among the 284 true monocytes, predictions of *immature granulocyte* rose from **95 with raw pixels to 135 with 100 PCs**. Among the 311 true erythroblasts, predictions of *platelet* rose from **2 to 25**. These are counts of specific wrong labels, not just changes in an aggregate score.

## 5. What do those errors look like?

![Three labeled BloodMNIST test images: original, 100-PC reconstruction and 500-PC reconstruction, each with the corresponding LDA prediction](results_classification/fig1_cell_examples.png)

*Figure 3. Read each row from left to right.* The true label is on the left; the text below each image is the LDA prediction for that representation. We show the first test image matching each stated prediction pattern rather than choosing images by appearance.

- **Monocyte, image 33.** The dark central region remains visible in the 100-PC reconstruction, yet the prediction changes to *immature granulocyte*. At 500 PCs the model again predicts *monocyte*. Exactly **40 of 284** test monocytes followed this three-model pattern.
- **Erythroblast, image 188.** Both raw and 500-PC LDA predict *erythroblast*; 100-PC LDA predicts *platelet*. This pattern occurred for **23 of 311** test erythroblasts.
- **Platelet, image 26.** All three models predict *platelet*, as they did for **451 of 470** test platelets. A visibly smoother reconstruction does not necessarily change the decision.

These examples connect the numerical results to actual images. They do **not** establish which anatomical detail caused any one prediction.

## 6. Conclusion and limits

For the two lecture classifiers tested here, **500-PC LDA** gave the strongest result: **80.42% accuracy** using **78.74% fewer input features per image** than raw RGB. The strongest evidence against using explained variance alone is the 100-PC result: it retained more than 90% of training variance, yet monocyte recall fell by **13.38 percentage points** and erythroblast recall by **9.97 points** relative to raw-pixel LDA.

This is a comparison on **one official test split**, not a repeated-split or external validation study. The 100-PC error analysis was motivated by the initial results and should be read as exploratory. We measured feature count, not on-disk compression: storing a working PCA model also requires its mean and basis. Finally, the predictions distinguish eight known dataset labels; the experiment does not evaluate unknown cell types or clinical use.

## 7. Reproducing and checking the results

From the folder containing this report:

```bash
python -m pip install -r requirements.txt
python classification.py
python report_figures.py
```

The classification script downloads the official 28-pixel dataset if needed and verifies its MD5 (`7053d0359d879ad8a5505303e11de1dc`). For an existing copy, use `python classification.py --data /path/to/bloodmnist.npz`. The experiment uses the predefined splits, not a random resplit.

| To check this claim | Open this file |
|---|---|
| Why 500 PCs were selected | [Validation scores for every candidate](results_classification/exp1_validation.csv) |
| Test counts, accuracy, and macro-F1 | [Overall results](results_classification/exp1_classification.csv) |
| Gains and losses by cell type | [Per-class results](results_classification/exp2_per_class.csv) and [confusion counts](results_classification/exp2_confusion_counts.csv) |
| Which images changed from correct to wrong or vice versa | [One row per test image](results_classification/test_predictions.csv) |
| Which methods came from lecture | **C2:** centering, PCA scores, reconstruction and variance. **C3:** least squares with indicator responses. **C4:** multiclass LDA. The paired error analysis and 100-PC comparison are project design choices. |
