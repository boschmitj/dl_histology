import argparse
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import torch
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights
from torch.nn.functional import cosine_similarity
from torch.utils.data import DataLoader
from torch import nn
from dataloader.dataloader import HistologyDataset
from torchvision.transforms import v2
import random
import math
import matplotlib.pyplot as plt

# Register a forward hook to the model's last pre-linear layer, as in
# https://discuss.pytorch.org/t/how-can-l-load-my-best-model-as-a-feature-extractor-evaluator/17254/6
# https://discuss.pytorch.org/t/how-can-i-replace-the-forward-method-of-a-predefined-torchvision-model-with-my-customized-forward-function/54224/8
class MobileSimilarity(nn.Module):
    """Custom class taking MobileNet model, adapting its forward mnethod so that the feature representation is returned for similarity search"""
    def __init__(self, base_model):
        super().__init__()
        self.features = nn.ModuleList(base_model.children())[:-1] # includes everything up to AdaptiveAvgPool2d, but not the FC layers
        self.features = nn.Sequential(*self.features)

    def forward(self, input_imgs):
        output = self.features(input_imgs)
        return output

def score_indexedset(exemplar, model, preproc, simfct, indexset, ds, device, *args):
    model.to(device)
    model.eval()
    
    indexed_dataloader = DataLoader(dataset=ds[indexset], batch_size=32)
    similarities = []

    with torch.no_grad():
        exemplar = exemplar.to(device)
        exemplar = preproc(exemplar)
        exemplar_repr = model(exemplar) # exemplar should already have a batch dimension
        for i, sample in enumerate(indexed_dataloader):
            imgs = sample["image"]
            imgs = preproc(imgs).to(device)
            imgs_repr = model(imgs)
            similarity = simfct(imgs_repr, exemplar_repr)
            similarities.extend(similarity.cpu().tolist()) # move back to cpu and convert to list
        return torch.as_tensor(similarities)

def cosine_sim(imgs_repr, exemplar_repr):
    # H and W are both 1, so squeeze them away to get tensors
    # of shape [32, 960], compute a cosine similarity across the channel dimension
    # between output imgs and the reference img (broadcasting applies)
    imgs_repr = imgs_repr.squeeze(dim=[-2, -1])
    exemplar_repr = exemplar_repr.squeeze(dim=[-2, -1])
    return cosine_similarity(imgs_repr, exemplar_repr, dim=1)

def similarity_preprocessing():
    weights = MobileNet_V3_Large_Weights.DEFAULT
    return v2.Compose([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=weights.transforms().mean, std=weights.transforms().std)
    ])

# Of course one needs to pass in similarities corresponding to the matches/indexset passed to score_indexedset
def visualize_k(pattern, ds, indexset, similarities, k=10, top_k=True, ncols=4, block=False, patch_number=None, patch_index=None):
    nrows = math.ceil((k+1)/ncols)
    matches = ds[indexset]
    fig, axs = plt.subplots(nrows=nrows, 
                            ncols=ncols,
                            squeeze=False,
                            figsize=(4*ncols, 4*nrows),
                            dpi=150)
    title = "Top Matches" if top_k else "Bottom Matches"
    if patch_number is not None:
        title += f" - Patch {patch_number}"
    if patch_index is not None:
        title += f" (dataset index {patch_index})"
    fig.suptitle(title)
    sorted_sims = torch.argsort(similarities, descending=top_k)
    counter = 0
    for i in range(nrows):
        for j in range(ncols):
            axs[i, j].set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])
            if counter >= k+1: 
                axs[i, j].axis("off") # Hide the empty subplots
                continue
            if i==0 and j==0:
                axs[i, j].imshow(pattern.squeeze(0).permute(1,2,0))
                title = "Search Pattern"
            else:
                axs[i, j].imshow(matches[sorted_sims[counter-1]]["image"].permute(1,2,0))
                score = similarities[sorted_sims[counter-1]].item()
                title = f'{"Top" if top_k else "Bottom"}-{counter-1}-Match, Score: {score:.2f}'
            axs[i, j].set_title(title, y=-0.1, fontsize=14)
            counter+=1

    # So that calling loop can keep running
    plt.show(block=block)

def sorted_inds_masksim(mask_exemplar, sortedinds, ds, *args):
    sorted_matches = ds[sortedinds] # Hopefully there is no randomization still (shuffle is False) so that these match
    masks = torch.stack([s["mask"] for s in sorted_matches], dim=0)
    imgs = torch.stack([s["image"] for s  in sorted_matches], dim=0)

    v_candidate_masks = (masks > 0).sum(dim=(2,3)) / (masks.size(2)*masks.size(3))
    v_exemplar_masks = (mask_exemplar > 0).sum(dim=(-2, -1)) / (masks.size(-2)*masks.size(-1))

    def neg_rmse_measure(avg_over_top_k, v_candidate_masks, v_exemplar_masks):
        # Question is whether candidates are in the correct order, if so we can do the following
        vs_top_k = v_candidate_masks[:avg_over_top_k, :-1]
        # Important: Dont average over the whole [k, m_num] before taking root
        # Instead, average over the mask dim, take the sqrt, and then average the statistic
        return -(torch.mean(torch.sqrt(torch.mean((vs_top_k - v_exemplar_masks[:-1])**2, dim=-1)))) 

    def neg_rmse_weighted(v_candidate_masks, v_exemplar_masks):
        v_candidate_masks_no_bg = v_candidate_masks[:, :-1]
        one_over_k_vector, normalizer = compute_reciprocal_rank_utils(v_candidate_masks_no_bg)
        raw_metric_vector = torch.sqrt(torch.mean((v_candidate_masks_no_bg - v_exemplar_masks[:-1])**2, dim=-1))
        weighted_metrics = one_over_k_vector * raw_metric_vector
        return -torch.sum(weighted_metrics) / normalizer

    def chi2_measure(avg_over_top_k, v_candidate_masks, v_exemplar_masks):
        v_exemplar_masks_three = v_exemplar_masks[:3]
        vs_top_k = v_candidate_masks[:avg_over_top_k, :3]
        return torch.mean(chi2(vs_top_k, v_exemplar_masks_three))

    def chi2_weighted(v_candidate_masks, v_exemplar_masks):
        v_exemplar_masks_three = v_exemplar_masks[:3]
        v_candidate_masks_three = v_candidate_masks[:, :3]
        one_over_k_vector, normalizer = compute_reciprocal_rank_utils(v_candidate_masks_three)
        raw_chi2_vector = chi2(v_candidate_masks_three, v_exemplar_masks_three)
        weigthed_chi2 = raw_chi2_vector * one_over_k_vector
        return torch.sum(weigthed_chi2) / normalizer

    def chi2(v_candidate_masks, v_exemplar_masks, width=1):
        greater_0_if = (v_candidate_masks + v_exemplar_masks > 0).int()
        fraction = ((v_candidate_masks - v_exemplar_masks)**2) / (v_exemplar_masks + v_candidate_masks + 1e-8)
        return torch.exp(-width * torch.sum(greater_0_if * fraction, dim=-1))

    def compute_reciprocal_rank_utils(v_candidate_masks):
        ranks = torch.arange(1, v_candidate_masks.shape[0]+1)
        one_over_k_vector = 1.0 / ranks
        normalizer = torch.sum(one_over_k_vector)
        return one_over_k_vector, normalizer

    measures = torch.tensor([
        neg_rmse_measure(5, v_candidate_masks, v_exemplar_masks),
        neg_rmse_measure(20, v_candidate_masks, v_exemplar_masks),
        neg_rmse_weighted(v_candidate_masks, v_exemplar_masks),
        chi2_measure(5, v_candidate_masks, v_exemplar_masks),
        chi2_measure(20, v_candidate_masks, v_exemplar_masks),
        chi2_weighted(v_candidate_masks, v_exemplar_masks)
    ])

    return measures

def construct_indexset(ds, num_candidates, num_patches=0, one_class_suffices=False):
    """Constructs an indexset with candidates and patch indices randomly, only samples with suitable masks are used"""
    checked_inds = []
    candidates_indices = []
    patches_indices = []
    counter = 0
    while(not(num_candidates == len(candidates_indices)) or not(num_patches == len(patches_indices))):
        if counter == 1e6:
            raise Exception("Indexset could not be constructed. Maybe provide lower candidate and patch numbers")
        rand_idx = random.randrange(len(ds))
        if rand_idx in checked_inds:
            continue
        checked_inds.append(rand_idx)
        sample_mask = (ds[rand_idx]["mask"][:3] > 0).int()
        if one_class_suffices:
            if not ((sample_mask > 0).int().sum()) >= torch.tensor([1]):
                continue
        else:
            if not ((sample_mask > 0).int().sum(dim=(1,2)) >= torch.tensor([10, 10, 10])).sum() == 3: # This would mean at least 10 pixels for each of the first 3 classes must exist
                continue
        if not len(candidates_indices) == num_candidates:
            candidates_indices.append(rand_idx)
        elif not len(patches_indices) == num_patches:
            patches_indices.append(rand_idx)
        else:
            break

    return candidates_indices, patches_indices

def evaluate_similarity_search(model, preproc, dataset, visualize=False, candidate_indices=None, patches_indices=None, device=None, include_search_patch=False):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    val_dataset = dataset
    if not candidate_indices and not patches_indices:
        candidate_indices, patches_indices = construct_indexset(val_dataset, 250, 10)

    patches = val_dataset[patches_indices]

    if visualize:
        print("Will plot ALL the similarities when done with all patches, dont be surprised :D")

    metric_measurements = []
    for i, (patch_index, sample) in enumerate(zip(patches_indices, patches)):
        print(f"===== Patch {i} =====", end="\r")
        patch_candidates = list(candidate_indices)
        if include_search_patch and patch_index not in patch_candidates:
            patch_candidates.append(patch_index)
        pattern = sample["image"]
        similarities = score_indexedset(pattern.unsqueeze(0),
                                model,
                                preproc,
                                cosine_sim,
                                patch_candidates,
                                val_dataset,
                                device)
        sorted_sims = torch.argsort(similarities, descending=True)
        # We have to permute the candidate indices so that they are in the order of the sorted_sims
        # in other words: sort candidate_indices by sorted_sims
        # https://stackoverflow.com/questions/3260427/sort-list-by-given-order-of-indices
        global_sorted_indices = [patch_candidates[i] for i in sorted_sims]
        metric_measurements.append(sorted_inds_masksim(sample["mask"], global_sorted_indices, val_dataset))

        if visualize:
            for top_k in (True, False):
                visualize_k(
                    pattern,
                    val_dataset,
                    patch_candidates,
                    similarities,
                    10,
                    top_k=top_k,
                    block=not visualize,
                    patch_number=i + 1,
                    patch_index=patch_index
                )

    metric_measurements = torch.stack(metric_measurements).mean(dim=0)
    print("===EVALUATION===")
    print(f"Top-5-neg-RMSE: {metric_measurements[0]}")
    print(f"Top-20-neg-RMSE: {metric_measurements[1]}")
    print(f"Weighted neg-RMSE: {metric_measurements[2]}")
    print(f"Top-5-Chi2-Similarity: {metric_measurements[3]}")
    print(f"Top-20-Chi2-Similarity: {metric_measurements[4]}")
    print(f"Weighted Chi2-Similarity {metric_measurements[5]}")
    return metric_measurements

def main(dataset_root, project_root, device=None, include_search_patch=False):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dataset_root = Path(dataset_root).expanduser().resolve()
    project_root = Path(project_root).expanduser().resolve()
    artifact_dir = project_root / "src" / "train"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    candidates_path = artifact_dir / "candidates.pt"
    patches_path = artifact_dir / "patches.pt"

    preproc = similarity_preprocessing()

    model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)

    val_dataset = HistologyDataset(dataset_root / "val")
    try:
        candidate_indices = torch.load(candidates_path, map_location=device, weights_only=True).tolist()
        patches_indices = torch.load(patches_path, map_location=device, weights_only=True).tolist()
    except FileNotFoundError:
        candidate_indices, patches_indices = construct_indexset(val_dataset, 250, 10)
        torch.save(torch.tensor(candidate_indices), candidates_path)
        torch.save(torch.tensor(patches_indices), patches_path)

    visualize = True
    if visualize:
        plt.ion()
    similarity_model = MobileSimilarity(model)
    if include_search_patch:
        print("Including each search patch in its candidate set.")
    evaluate_similarity_search(
        similarity_model, preproc, val_dataset, visualize,
        candidate_indices=candidate_indices, patches_indices=patches_indices,
        device=device, include_search_patch=include_search_patch
    )
    if visualize:
        plt.show(block=visualize)
        

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, help="Directory containing train/ and val/")
    parser.add_argument("--project-root", required=True, help="Project root for model and result files")
    parser.add_argument("--device", default=None, help="Torch device, e.g. cpu or cuda")
    parser.add_argument(
        "--include-search-patch", action="store_true",
        help="Include each search patch among its candidates for plausibility check"
    )
    args = parser.parse_args()
    main(args.dataset_root, args.project_root, args.device, args.include_search_patch)