# Mandatory Coding Task

**Team:** Joshua Kretschmer: 3727077

## Dataset and dependencies

`--dataset-root` must point to a directory with the dataset of the following structure: data -> `<split-name>` -> `imgs/masks`.

Required packages are reported in `requirements.txt`.

Run the commands from the repository root. For phase 2 and 3 use the same `--project-root` (`.`). Candidate and search-patch lists are saved under `<project-root>/src/train/` and reused in Phase 3.  

This submission uses MobileNetV3Large

## Commands

**Phase 1: checks and mask visualization**  
If checks fail, it is reported. `--indices` represents the image indices to plot the masks for. Can be only one, too.

```bash
python src/dataloader/dataloader.py --dataset-root ./data --indices 0 1 2
```

**Phase 2: simsearch, ranking, six measures, top and bottom plots**  
I have configured it so that the top/bottom k candidates for all 10 search patches are plotted at the end in one figure each, so that it doesnt block the rest of the code. Don't be surprised by the number of windows opening... :D Evaluation metrics are printed alongside to the console.
```bash
python src/sim_search/similarity_search.py --dataset-root ./data --project-root .
```

For the plausibility check, add `--include-search-patch`. This adds each query to its candidate list, so it should rank with similarity `1.00`.

```bash
python src/sim_search/similarity_search.py --dataset-root ./data --project-root . --include-search-patch
```

**Phase 3: train, evaluate and plot using the fine-tuned model**  
Since you probably don't want to repeat training (it doesnt take too on a reasonable GPU, but...) use the `--use-trained` flag. It finds the model weights `model_weights.pt` at `src/train/` and loads them. If you omit it, model will be trained.  
The reproduction route is already included here, but you can run the command further down for good measure.

```bash
python src/train/train.py --dataset-root ./data --project-root . --use-trained
```

**At last, reproduction routine**

```bash
python src/train/reproduction.py --dataset-root ./data --project-root .
```

## Notes

- The saved fine-tuned weights, fixed Phase 2 indices, reproduction candidate indices, and reference logits are in `<project-root>/src/train/`.
- I noticed that the score for the top candidate similarities finds actually degrades heavily (sometimes 20%) after fine-tuning, despite the metrics getting better. Why is this?
- Phase 3 reuses the Phase 2 candidate and search-patch lists. Similarity scoring uses the same preprocessing in Phase 2 and Phase 3 (normalization only, so no resize/crop). Classifier training and reproduction use MobileNet's default transform. (I hope this is what was meant.)

