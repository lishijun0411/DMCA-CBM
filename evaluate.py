import argparse
import json
from pathlib import Path

import torch
from torch import nn

from concepts import load_concept_bank
from data import build_dataloaders
from train import build_model, validation


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a DMCA-CBM checkpoint.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--concept-file", required=True)
    parser.add_argument("--num-classes", required=True, type=int)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", default=None)
    parser.add_argument("--model", default="dmca", choices=["dmca", "simple_cbm"])
    parser.add_argument("--backbone", default="dinov2", choices=["dinov2"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main():
    config = parse_args()
    if not torch.cuda.is_available() and config.device.startswith("cuda"):
        config.device = "cpu"
    config.freeze_backbone = True
    config.num_class = config.num_classes

    concept_list = load_concept_bank(config.concept_file)
    loaders = build_dataloaders(
        data_root=config.data_root,
        batch_size=config.batch_size,
        eval_batch_size=config.batch_size,
        num_workers=config.num_workers,
        image_size=config.image_size,
    )
    if config.split not in loaders:
        raise ValueError(f"Requested split is unavailable: {config.split}")

    model = build_model(config, concept_list)
    checkpoint = torch.load(config.checkpoint, map_location=config.device)
    state_dict = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict, strict=True)

    metrics = validation(
        model,
        loaders[config.split],
        nn.CrossEntropyLoss().to(config.device),
        config.device,
    )
    print(metrics)
    if config.output:
        output_path = Path(config.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2)


if __name__ == "__main__":
    main()
