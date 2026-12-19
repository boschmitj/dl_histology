import argparse
import sys
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import os
from PIL import Image
from torchvision.transforms import v2
import numpy

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

class HistologyDataset(Dataset):
    """Histology Dataset."""

    def __init__(self, 
                 ds_dir, 
                 img_dir_r="imgs", 
                 mask_dir_r="masks", 
                 transform=None):
        self.img_path = Path(ds_dir) / img_dir_r
        self.mask_path = Path(ds_dir) / mask_dir_r
        transforms = [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
        if transform is not None:
            transforms.append(transform)
        self.transform = v2.Compose(transforms)

    def target_transform(self, mask):
        mask_t = torch.from_numpy(mask)
        mask_t = mask_t.moveaxis(-1, 0)
        mask_t = mask_t.to(dtype=torch.int) # Will get a gt_cpu not implemented for UInt16 error when keeping original UInt16 when later comparing (mask_t > 0)
        return mask_t

    def __len__(self):
        # Get the number of items in imgs and masks subdirs for dataset.
        # If the number of items in imgs and masks for one split
        # do not match, raise an Exception.
        # Otherwise return the number of items
        img_len = len(next(os.walk(self.img_path))[2]) # Get only the length of filename list
        mask_len = len(next(os.walk(self.mask_path))[2]) 
        if img_len != mask_len:
            raise Exception("The number of images and masks should be equal! Got", img_len, ",", mask_len)

        return img_len

    def load_single_sample(self, index):
        img_name = "img_{}.png".format(index)
        mask_name = "mask_{}.npy".format(index)

        img = Image.open(self.img_path / img_name)
        img = self.transform(img)
        mask = numpy.load(self.mask_path / mask_name)
        mask = self.target_transform(mask)
        sample = {"image": img, "mask": mask}
        return sample
    
    def __getitem__(self, index):

        if isinstance(index, int):
            return self.load_single_sample(index)

        if torch.is_tensor(index):
            index = index.tolist()

        samples=[]
        for idx in index:
            samples.append(self.load_single_sample(idx))
        
        return samples


class DataloaderTest:
    def __init__(self, train_dataset, val_dataset):
        self.train = train_dataset
        self.val = val_dataset

    def test(self):
        self.test_img_shape(self.train)
        self.test_mask_shape(self.train)
        self.test_train_len(self.train)
        self.test_val_len(self.val)
        self.test_img_type(self.train)
        self.test_mask_type(self.train)

    def test_img_shape(self, dataset):
        image, _ = next(iter(dataset)).values()
        assert image.shape == (3, 256, 256), "Shape of image should be [C, H, W], i.e. [3, 256, 256]"

    def test_mask_shape(self, dataset):
        _, mask = next(iter(dataset)).values()
        assert mask.shape == (6, 256, 256), "Shape of mask should be [C, H, W], i.e. [6, 256, 256]"

    def test_train_len(self, train_dataset):
        assert len(train_dataset) == 2722, "Dataset length should be 2656"

    def test_val_len(self, val_dataset):
        assert len(val_dataset) == 2523, "Dataset length should be 2656"

    def test_img_type(self, dataset):
        image, _ = next(iter(dataset)).values()
        assert isinstance(image, torch.Tensor), "Image should be a tensor"

    def test_mask_type(self, dataset):
        _, mask = next(iter(dataset)).values()
        assert isinstance(mask, torch.Tensor), "Mask should be a tensor"


def main(dataset_root, indices=(0,)):
    train_dataset = HistologyDataset(Path(dataset_root) / "train")
    val_dataset = HistologyDataset(Path(dataset_root) / "val")
    DataloaderTest(train_dataset, val_dataset).test()

    if isinstance(indices, int):
        indices = [indices]
    if not indices:
        raise ValueError("Provide at least one validation image index")
    invalid_indices = [index for index in indices if not 0 <= index < len(val_dataset)]
    if invalid_indices:
        raise IndexError(f"Image indices outside the validation set: {invalid_indices}")

    from exploration.visualization import draw_seg_masks
    draw_seg_masks([val_dataset[index] for index in indices], one_class_per_image=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, help="Directory containing train/ and val/")
    parser.add_argument(
        "--indices", "--index", type=int, nargs="+", default=[0],
        help="One or more validation image indices to visualize"
    )
    args = parser.parse_args()
    main(args.dataset_root, args.indices)