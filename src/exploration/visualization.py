import numpy as np
from PIL import Image
import PIL
import matplotlib.pyplot as plt
import torch
import torchvision.transforms.functional as F
from torchvision.io import read_image
from torchvision.utils import draw_segmentation_masks
import pathlib

idx_to_label = ["Neoplastic cells", "Inflammatory", "Soft tissue", "Dead Cells", "Epithelial", "Background"]

# https://docs.pytorch.org/vision/0.10/auto_examples/plot_visualization_utils.html
def vis_masks(imgs_w_masks, origs=[], scores=None, block=True):
    if not isinstance(imgs_w_masks, list):
        imgs_w_masks = [[imgs_w_masks]]

    add_dims = int(len(origs)/len(imgs_w_masks))

    # will have ncols for the different classes and nrows for the different sample images
    fig, axs = plt.subplots(nrows=len(imgs_w_masks), 
                            ncols=len(imgs_w_masks[0])+add_dims, 
                            squeeze=False, 
                            figsize=(6*(len(imgs_w_masks[0])+add_dims), # 6 Inch HW for each figure
                                     6*(len(imgs_w_masks)+add_dims)),
                            dpi=150)

    for i in range(len(imgs_w_masks)):
        orig = origs[i]
        row = imgs_w_masks[i]
        ranking_title=None
        if scores is not None:
            print("Score shape",scores[i].shape)
            ranking_title=f"Rank {i+1}. Score: {round(scores[i].item(),2)}"
        for j in range(len(row)+1):
            if j == 0:
                orig = orig.detach()
                orig = F.to_pil_image(orig)
                img = orig
                title = "Original Image" if ranking_title is None else ranking_title
            else:
                img = row[j-1] # since we skipped one/first idx
                img = img.detach()
                img = F.to_pil_image(img)
                title = idx_to_label[j-1]
            axs[i, j].imshow(np.asarray(img))
            axs[i, j].set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])
            axs[i, j].set_title(title, fontsize=12)
    plt.show(block=block)

def draw_seg_masks(samples, scores=None, one_class_per_image=False, block=True, up_to_class=None):
    imgs_with_masks = []
    orig_imgs = []
    test_counter = 0
    for sample in samples:
        print(f"Sampe {test_counter}")
        test_counter+=1
        img = sample["image"]
        mask = sample["mask"]
        if up_to_class is not None:
            mask = mask[:up_to_class, :, :]
        orig_imgs.append(img)
        print("Shape of the mask", mask.shape)

        mask = mask > 0 # Convert to bool (There is not only 0/1, there are also ids for the classes, that idk what they do :)

        if one_class_per_image:
            imgs_with_masks.append([
                draw_segmentation_masks(img, masks=mask[k, :, :], alpha=0.5) # instead of putting all the masks into one overlay create one image for each mask
                for k in range(mask.shape[0])
            ])
        else:
            print("Here B")
            imgs_with_masks.append([draw_segmentation_masks(img, mask, alpha=0.5)])

    vis_masks(imgs_with_masks, orig_imgs, scores, block)