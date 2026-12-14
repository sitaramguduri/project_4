"""Plot original test images beside their PCA reconstructions and LDA labels."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = ["Basophil", "Eosinophil", "Erythroblast", "Immature granulocyte",
         "Lymphocyte", "Monocyte", "Neutrophil", "Platelet"]


def cell_examples(images, mean, basis, pred, out):
    names = NAMES
    counts = []
    fig, axes = plt.subplots(3, 3, figsize=(7.9, 7.6))
    fig.subplots_adjust(left=.25, right=.98, top=.85, bottom=.075, hspace=.53, wspace=.25)
    fig.suptitle("The same cell, seen through three representations", fontsize=17, y=.98)
    fig.text(.5,.923,"Labels below images are LDA predictions.",ha="center",fontsize=11)
    for col,title in enumerate(["Original pixels","100 PCs","500 PCs"]):
        axes[0,col].set_title(title,fontsize=12,fontweight="bold",pad=9)

    # First test image matching each pre-specified pattern, in official test order.
    for row,(truth,mid) in enumerate([(5,3),(2,7),(7,7)]):
        cases = pred[(pred.true_id==truth)&(pred.raw==truth)&(pred.pc100==mid)&(pred.pc500==truth)]
        sample = cases.iloc[0]
        i = int(sample.test_index)
        image = images[i]/255
        imgs = [image]
        for k in [100,500]:
            P = basis[:,:k]
            flat = mean + ((image.ravel()-mean) @ P) @ P.T
            imgs.append(flat.reshape(28,28,3).clip(0,1))
        for col,(result,method) in enumerate(zip(imgs,["raw","pc100","pc500"])):
            ax = axes[row,col]
            ax.imshow(result,interpolation="nearest")
            ax.set(xticks=[],yticks=[])
            for edge in ax.spines.values():
                edge.set_visible(False)
            label = int(sample[method])
            ax.set_xlabel(names[label],fontsize=10,color="#994020" if label!=truth else "#173b42")
        axes[row,0].text(-.25,.5,f"True label\n{names[truth]}\nTest #{i}",ha="right",va="center",
                         fontsize=11,transform=axes[row,0].transAxes)
        counts.append((i, names[truth], names[mid], len(cases)))
    fig.text(.5,.012,"Reconstructions are shown for illustration. PCA-LDA classified the scores, not the reconstructed pixels.",
             ha="center",fontsize=9)
    fig.savefig(out / "fig1_cell_examples.png", dpi=175)
    plt.close(fig)
    return counts
