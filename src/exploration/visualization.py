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
def vis_masks(imgs_w_masks, origs=[]):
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
        for j in range(len(row)+1):
            if j == 0:
                orig = orig.detach()
                orig = F.to_pil_image(orig)
                img = orig
                title = "Original Image"
            else:
                img = row[j-1] # since we skipped one/first idx
                img = img.detach()
                img = F.to_pil_image(img)
                title = idx_to_label[j-1]
            axs[i, j].imshow(np.asarray(img))
            axs[i, j].set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])
            axs[i, j].set_title(title, y=-0.1, fontsize=14)

# Select some test images and their masks
img_base_path = pathlib.Path("../../data/test/imgs")
mask_base_path = pathlib.Path("../../data/test/masks")

imgs_with_masks = []
orig_imgs = []
for i in range(5):
    img_path = img_base_path / f"img_{i}.png"
    mask_path = mask_base_path / f"mask_{i}.npy"

    img = read_image(img_path)
    orig_imgs.append(img)

    mask = np.load(mask_path)
    mask = np.moveaxis(mask, -1, 0) # [Masks, H, W] needed for masks argument in draw_segmentation_masks
    mask = torch.from_numpy(mask > 0) # Convert to bool (There is not only 0/1, there are also ids for the classes, that idk what they do :)
    
    imgs_with_masks.append([
        draw_segmentation_masks(img, masks=mask[k, :, :], alpha=0.5) # instead of putting all the masks into one overlay create one image for each mask
        for k in range(mask.shape[0])
    ])