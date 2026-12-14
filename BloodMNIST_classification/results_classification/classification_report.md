# Classification comparison: BloodMNIST

Training 11,959 · validation 1,712 · test 3,421 images · 2,352 original features (28 × 28 × 3).

## Experiment 1: Raw pixels versus PCA features

Indicator regression fits eight one-hot targets and chooses the largest score. LDA uses a shared within-class covariance. PCA was fitted on training pixels only. Validation accuracy selected the component count (ties: higher macro-F1, then smaller dimension).

Selected dimensions: indicator regression **500**; LDA **500**. The 100-PC LDA row is a separate, fixed compression check.

| Classifier | Input | Correct / test | Accuracy | Macro-F1 |
| --- | --- | --- | --- | --- |
| Indicator regression | raw | 2,520 / 3,421 | 73.66% | 70.14% |
| Indicator regression | pc500 | 2,546 / 3,421 | 74.42% | 70.10% |
| LDA | raw | 2,678 / 3,421 | 78.28% | 76.07% |
| LDA | pc100 | 2,584 / 3,421 | 75.53% | 71.83% |
| LDA | pc500 | 2,751 / 3,421 | 80.42% | 78.18% |

Accuracy weights every image equally; macro-F1 weights each of the eight classes equally.

## Experiment 2: Which cell types account for the change?

The first 100 PCs retained 90.49% of training variance versus 99.50% for 500 PCs. The table shows LDA recall: the percentage of images of each true type correctly classified.

| True class | Raw | 100 PCs | 500 PCs | 100 PCs − raw (pp) |
| --- | --- | --- | --- | --- |
| Basophil | 57.79% | 51.23% | 60.66% | -6.56 |
| Eosinophil | 89.26% | 90.54% | 90.38% | +1.28 |
| Erythroblast | 76.21% | 66.24% | 76.53% | -9.97 |
| Immature granulocyte | 64.59% | 60.62% | 67.36% | -3.97 |
| Lymphocyte | 74.49% | 70.78% | 76.13% | -3.70 |
| Monocyte | 59.51% | 46.13% | 63.03% | -13.38 |
| Neutrophil | 83.93% | 87.09% | 87.54% | +3.15 |
| Platelet | 97.87% | 96.60% | 98.72% | -1.28 |

At 100 PCs, LDA made 94 fewer correct predictions than with raw pixels. Monocytes (38 fewer correct) and erythroblasts (31 fewer) accounted for the largest losses. At 500 PCs, LDA gained 73 correct predictions and recall rose for all eight classes. For indicator regression, the overall gain concealed a drop in basophil recall from 36.07% to 25.00%.

## Experiment 3: Reconstructions and predicted labels

![BloodMNIST test images alongside their 100- and 500-PC reconstructions and LDA predictions](fig1_cell_examples.png)

Examples are the first test images matching each stated prediction pattern, not a random sample. Predictions use the scores, not the reconstructed RGB pixels.

| Test index | True class | Raw prediction | 100-PC prediction | 500-PC prediction | Test images matching this pattern |
| --- | --- | --- | --- | --- | --- |
| 33 | Monocyte | Monocyte | Immature granulocyte | Monocyte | 40 |
| 188 | Erythroblast | Erythroblast | Platelet | Erythroblast | 23 |
| 26 | Platelet | Platelet | Platelet | Platelet | 451 |

## Conclusion

On this test split, retaining about 90% of image variance was not enough to preserve LDA accuracy. With 500 PCs, LDA used 78.74% fewer inputs than raw pixels and exceeded the raw baseline. Per-class results matter because an overall gain need not benefit every class.

## Reproduce

From the extracted folder, install dependencies with `python -m pip install -r requirements.txt` and run `python classification.py`. For an existing dataset use `python classification.py --data /path/to/bloodmnist.npz`. The script regenerates this folder and writes `classification_output.txt` beside the code.
