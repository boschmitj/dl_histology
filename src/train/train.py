from sim_search.similarity_search import construct_indexset, MobileSimilarity, evaluate_similarity_search
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights
from dataloader.dataloader import HistologyDataset
from torch.utils.data import DataLoader
import torch
import matplotlib.pyplot as plt
from torch import nn
from copy import deepcopy
import numpy as np
import random

def train(model, train_ds, val_ds, preproc, optimizer, criterion, device, epochs=20, early_stopping_after=3):
    train = DataLoader(train_ds, batch_size=32, shuffle=True)

    val = DataLoader(val_ds, batch_size=32, shuffle=False)

    losses = []
    accuracies = []
    val_losses = []

    model.to(device)

    best_weigths = None
    best_accuracy = None
    early_stopping_counter = 0
    best_epoch = None
    for epoch in range(epochs):
        model.train()
        print(f"Epoch {epoch}")
        for i, samples in enumerate(train):
            print(f"Batch {i}, {len(samples)} samples.", end="\r")
            optimizer.zero_grad()
            imgs = samples["image"].to(device)
            masks = samples["mask"].to(device)
            y_true = ((masks[:, :3, :, :] > 0).sum(dim=(2,3)) >= torch.tensor([1., 1., 1.], device=device)).to(torch.float32)
            y_pred = model(preproc(imgs))
            loss = criterion(y_pred, y_true)
            losses.append(loss.item() / imgs.shape[0])
            loss.backward()
            optimizer.step()

        accs, val_loss = evaluate(model, preproc, val, device, criterion) # model.eval is called inside evaluate
        accuracies.append(accs)
        val_losses.append(val_loss)
        for i in range(accs.shape[0]):
            print(f"Accuracy of class {i}: {accs[i]}")

        score = accs.mean().item()

        if best_accuracy is None or score > best_accuracy:
            best_accuracy = score
            best_weigths = deepcopy(model.state_dict())
            best_epoch = epoch
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
            if early_stopping_counter >= early_stopping_after:
                print(f"Stopping early after {epoch+1} epochs")
                break
            print("No improvement made")

    print(f"Best epoch was epoch {best_epoch +1}")
    print(f"With Accuracies")
    for i in range(accuracies[best_epoch].shape[0]):
        print(f"Class {i}: {accuracies[best_epoch][i]}")

    if best_weigths is not None:
        model.load_state_dict(best_weigths)

    return losses, accuracies, val_losses 

def evaluate(model, preproc, val_dataloader, device, criterion=None):
    model.eval()
    model.to(device)
    
    all_preds = []
    trues = []
    total_loss = 0.0
    total_examples = 0
    for i, sample in enumerate(val_dataloader):
        img = sample["image"].to(device)
        mask = sample["mask"].to(device)
        y_true = ((mask[:, :3, :, :] > 0).sum(dim=(2,3)) >= 1).to(torch.float32)
        with torch.inference_mode():
            logits = model(preproc(img))
        if criterion is not None:
            total_loss += criterion(logits, y_true).item()
            total_examples += img.shape[0]
        preds =(logits > 0).int()

        all_preds.append(preds)
        trues.append(y_true)

    all_preds = torch.cat(all_preds, dim=0)
    trues = torch.cat(trues, dim=0)

    acc_per_class = (all_preds == trues).float().mean(dim=0)
    val_loss = total_loss / total_examples if criterion is not None else None
    return acc_per_class, val_loss

def prepare_model(model):
    model.classifier = nn.Sequential(
        nn.Linear(960, 1280),
        nn.GELU(),
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(1280, 3)
    )

    for idx, block in enumerate(model.features):
        if idx < 12:
            for param in block.parameters():
                param.requires_grad = False

def plot_train(losses, accuracies, val_losses):
    accuracies = torch.stack(accuracies).to(torch.device("cpu"))
    fig, axs = plt.subplots(1, 2, figsize=(16, 8))
    train_x = torch.arange(len(losses))
    axs[0].plot(train_x, losses, "-r", label="Train loss")
    if val_losses:
        val_x = (torch.arange(len(val_losses)) + 1) * (len(losses) / len(val_losses)) - 1
        axs[0].plot(val_x, val_losses, "--b", marker="o", label="Val loss")
    axs[0].set_xlabel("Batch")
    axs[0].set_ylabel("Loss")

    xs = torch.arange(accuracies.shape[0])
    axs[1].plot(xs, accuracies[:, 0], "-b", label="Cancer cells (val)")
    axs[1].plot(xs, accuracies[:, 1], "-c", label="Inflammatory cells (val)")
    axs[1].plot(xs, accuracies[:, 2], "-g", label="Connective cells (val)")
    axs[1].set_xlabel("Epoch")
    axs[1].set_ylabel("Accuracy")

def compute_acc_over_n_images(model, preproc, n, ds, device):
    indices = construct_indexset(ds, n)
    ds = ds[indices]
    val_dataloader = DataLoader(ds, batch_size=32, shuffle=False)
    accuracies, _ = evaluate(model, preproc, val_dataloader, device)
    return accuracies

def get_or_construct_indexset(val_ds):
    try:
        candidates = torch.load("candidates.pt")
        patches = torch.load("patches.pt")
    except FileNotFoundError:
        print("Candidate or Patches tensors were not found, creating and saving them for later runs")
        candidates, patches = construct_indexset(val_ds, 250, 10, one_class_suffices=True)
        candidates = torch.tensor(candidates, dtype=torch.int)
        patches = torch.tensor(patches, dtype=torch.int)
        torch.save(candidates, "candidates.pt")
        torch.save(patches, "patches.pt")
    return candidates.tolist(), patches.tolist()

def save_weights(model, overwrite=False, path="model_weights.pt"):
    try:
        loaded_state_dict = torch.load(path)
        if loaded_state_dict is not None and overwrite:
            torch.save(model.state_dict(), path)
    except FileNotFoundError:
        torch.save(model.state_dict(), path)
    return path

def eval_acc_trained(model, path_to_weights, preproc, val_ds, device):
    state_dict = torch.load(path_to_weights, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    candidates, _ = construct_indexset(val_ds, 200, 0, True)
    val_dataloader = DataLoader(val_ds[candidates], batch_size=32, shuffle=False)
    accuracies_trained, _ = evaluate(model, preproc, val_dataloader, device)
    for i in range(accuracies_trained.shape[0]):  
        print(f"Accuracy of class {i}: {accuracies_trained[i]}")
    return accuracies_trained

def reproduction_routine(candidate_path="candidates.pt", model_path="model_weights.pt", logits_path="saved_logits.pt"):
    print(f"Using the candidate list provided by {candidate_path}")
    candidates = torch.load(candidate_path).tolist()
    model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
    prepare_model(model)
    state_dict = torch.load(model_path, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    preproc = MobileNet_V3_Large_Weights.DEFAULT.transforms()
    val_ds = HistologyDataset("../../data/val")
    val_ds = val_ds[candidates]
    try:
        saved_logits = torch.load(logits_path)
    except FileNotFoundError:
        print("Logits not found, computing and saving them for subsequent runs.")
        logits = []
        for sample in DataLoader(val_ds):
            img = sample["image"]
            y_pred = model(preproc(img))
            logits.append(y_pred)
        logits = torch.stack(logits, dim=0)
        torch.save(logits, logits_path)
        print("Logits are now computed. You will have to rerun this function.")
        return

    print(f"Found existing logits: {logits_path}")
    print("Computing logits")
    logits = []
    for sample in DataLoader(val_ds):
        img = sample["image"]
        y_pred = model(preproc(img))
        logits.append(y_pred)
    logits = torch.stack(logits, dim=0)
    print("Comparing to saved logits")
    pairwise_dist = torch.linalg.norm(saved_logits - logits)
    mean_euclidean = pairwise_dist.mean()
    max_euclidean = pairwise_dist.max()
    print(f"Mean euclidean distance: {mean_euclidean}")
    print(f"Max euclidean distance: {max_euclidean}")

def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)

def main():
    seed_everything(3727077) # Joshua Kretschmer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
    prepare_model(model)
    preproc = MobileNet_V3_Large_Weights.DEFAULT.transforms()
    train_ds = HistologyDataset("../../data/train")
    val_ds = HistologyDataset("../../data/val")
    optimizer = torch.optim.Adam([
        {"params": [p for p in model.features.parameters() if p.requires_grad], "lr": 1e-5}, # Apply a lower lr to the backbone
        {"params": [p for p in model.classifier.parameters() if p.requires_grad], "lr": 1e-4} 
    ])
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    # first, take the base model, adapt its forward and compute the similarities and rankings
    similarity_model = MobileSimilarity(model)
    candidates, patches = get_or_construct_indexset(val_ds)
    pre_train_metrics = evaluate_similarity_search(similarity_model, preproc, val_ds, candidate_indices=candidates, patches_indices=patches)

    # then, finetune the network on the train dataset, measure the accuracy using the saved weights
    losses, accuracies, val_losses = train(model, train_ds, val_ds, preproc, optimizer, criterion, device, epochs=25, early_stopping_after=10)
    path_to_weights = save_weights(model, overwrite=True) # overwrite = True until finetuning done
    eval_acc_trained(model, path_to_weights, preproc, val_ds, device) # Evaluation Routine reusing the trained weights

    # next, recompute the similarities and rankings with the finetuned model
    model.load_state_dict(torch.load(path_to_weights, weights_only=True))
    trained_similarity_model = MobileSimilarity(model)
    post_train_metrics = evaluate_similarity_search(trained_similarity_model, preproc, val_ds, candidate_indices=candidates, patches_indices=patches)
    print("Delta similarity metrics:")
    delta_sims = post_train_metrics - pre_train_metrics
    for i in range(delta_sims.shape[0]):
        print(f"Metric {i}: {"+" if delta_sims[i] > 0 else ""}{delta_sims[i]}")
    plot_train(losses, accuracies, val_losses)

    # provide a val set of 100 images for reproducability
    print("Running reproduction routine")
    reproduction_routine()

if __name__ == "__main__":
    main()