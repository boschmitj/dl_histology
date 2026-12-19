import argparse
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import torch

from train.train import reproduction_routine


def main(dataset_root, project_root, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    reproduction_routine(dataset_root, project_root, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, help="Directory containing train/ and val/")
    parser.add_argument("--project-root", required=True, help="Project root for model and result files")
    parser.add_argument("--device", default=None, help="Torch device, e.g. cpu or cuda")
    args = parser.parse_args()
    main(args.dataset_root, args.project_root, args.device)
