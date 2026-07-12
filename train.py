import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn, optim

from concepts import load_concept_bank
from data import build_dataloaders, load_class_concepts
from model import DMCA, SimpleCBM
from utils import AverageMeter, prediction_metrics, set_seed, update_learning_rate


def parse_args():
    parser = argparse.ArgumentParser(description="Train DMCA-CBM.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--concept-file", required=True)
    parser.add_argument("--class-concept-file", default=None)
    parser.add_argument("--num-classes", required=True, type=int)
    parser.add_argument("--output-dir", default="outputs/dmca")

    parser.add_argument("--model", default="dmca", choices=["dmca", "simple_cbm"])
    parser.add_argument("--backbone", default="dinov2", choices=["dinov2"])
    parser.add_argument("--unfreeze-backbone", action="store_true")

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--vertical-flip", action="store_true")

    parser.add_argument("--optimizer", default="adamw", choices=["adamw", "adam", "sgd"])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--concept-weight", type=float, default=1.0)
    parser.add_argument("--consistency-weight", type=float, default=1e-3)
    parser.add_argument("--disable-concept-loss", action="store_true")

    parser.add_argument("--selection-split", default="val", choices=["val", "test"])
    parser.add_argument(
        "--selection-metric",
        default="accuracy",
        choices=["accuracy", "balanced_accuracy"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def build_model(config, concept_list):
    model_class = DMCA if config.model == "dmca" else SimpleCBM
    return model_class(
        concept_list=concept_list,
        model_name=config.backbone,
        config=config,
    ).to(config.device)


def build_optimizer(model, config):
    if config.optimizer == "sgd":
        return optim.SGD(
            model.parameters(),
            lr=config.lr,
            momentum=0.9,
            weight_decay=config.weight_decay,
        )
    if config.optimizer == "adam":
        return optim.Adam(model.parameters(), lr=config.lr)
    return optim.AdamW(
        [
            {
                "params": model.get_backbone_params(),
                "lr": config.lr * 0.1,
                "lr_scale": 0.1,
            },
            {
                "params": model.get_bridge_params(),
                "lr": config.lr,
                "lr_scale": 1.0,
            },
        ],
        weight_decay=config.weight_decay,
    )


def concept_supervision_loss(image_logits_dict, concept_label):
    loss_concepts = concept_label.new_tensor(0.0, dtype=torch.float32)
    start_index = 0
    for key, concept_logits in image_logits_dict.items():
        concept_count = concept_logits.shape[1]
        concept_target = concept_label[
            :, start_index : start_index + concept_count
        ].float()
        loss_concepts = loss_concepts + F.binary_cross_entropy_with_logits(
            concept_logits, concept_target
        )
        start_index += concept_count

    if start_index != concept_label.shape[1]:
        raise ValueError(
            "Concept-label width does not match the concepts returned by the model."
        )
    return loss_concepts / len(image_logits_dict)


def train_one_epoch(model, dataloader, criterion, optimizer, config):
    model.train()
    total_meter = AverageMeter()
    cls_meter = AverageMeter()
    concept_meter = AverageMeter()
    consistency_meter = AverageMeter()
    prediction_list = []
    label_list = []

    for batch in dataloader:
        data, label = batch[:2]
        concept_label = batch[2] if len(batch) == 3 else None
        data = data.float().to(config.device, non_blocking=True)
        label = label.long().to(config.device, non_blocking=True)
        if concept_label is not None:
            concept_label = concept_label.to(config.device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        cls_logits, image_logits_dict, loss_consistency = model(data)
        loss_cls = criterion(cls_logits, label)

        loss_concepts = data.new_tensor(0.0)
        if not config.disable_concept_loss:
            if concept_label is None:
                raise ValueError(
                    "Concept supervision is enabled, but the dataset returned no concept labels."
                )
            loss_concepts = concept_supervision_loss(
                image_logits_dict, concept_label
            )

        loss = (
            loss_cls
            + config.concept_weight * loss_concepts
            + config.consistency_weight * loss_consistency
        )
        loss.backward()
        optimizer.step()

        batch_size = data.size(0)
        total_meter.update(loss.item(), batch_size)
        cls_meter.update(loss_cls.item(), batch_size)
        concept_meter.update(loss_concepts.item(), batch_size)
        consistency_meter.update(loss_consistency.item(), batch_size)
        prediction_list.append(cls_logits.detach().cpu())
        label_list.append(label.detach().cpu())

    metrics = prediction_metrics(prediction_list, label_list)
    metrics.update(
        {
            "loss": total_meter.average,
            "loss_cls": cls_meter.average,
            "loss_concept": concept_meter.average,
            "loss_consistency": consistency_meter.average,
        }
    )
    return metrics


@torch.no_grad()
def validation(model, dataloader, criterion, device):
    model.eval()
    loss_meter = AverageMeter()
    prediction_list = []
    label_list = []

    for batch in dataloader:
        data, label = batch[:2]
        data = data.float().to(device, non_blocking=True)
        label = label.long().to(device, non_blocking=True)
        cls_logits, _, _ = model(data)

        loss_cls = criterion(cls_logits, label)
        loss_meter.update(loss_cls.item(), data.size(0))
        prediction_list.append(cls_logits.cpu())
        label_list.append(label.cpu())

    metrics = prediction_metrics(prediction_list, label_list)
    metrics["loss"] = loss_meter.average
    return metrics


def save_checkpoint(path, model, optimizer, epoch, best_metric, config):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
            "args": vars(config),
        },
        path,
    )


def train_net(model, loaders, config):
    criterion = nn.CrossEntropyLoss().to(config.device)
    optimizer = build_optimizer(model, config)
    output_dir = Path(config.output_dir)
    best_metric = -float("inf")
    history = []

    for epoch in range(config.epochs):
        learning_rate = update_learning_rate(
            optimizer,
            base_lr=config.lr,
            epoch=epoch,
            warmup_epochs=config.warmup_epochs,
            max_epochs=config.epochs,
        )
        train_metrics = train_one_epoch(
            model, loaders["train"], criterion, optimizer, config
        )
        selection_metrics = validation(
            model, loaders[config.selection_split], criterion, config.device
        )
        current_metric = selection_metrics[config.selection_metric]

        history.append(
            {
                "epoch": epoch + 1,
                "lr": learning_rate,
                "train": train_metrics,
                config.selection_split: selection_metrics,
            }
        )
        with (output_dir / "history.json").open("w", encoding="utf-8") as file:
            json.dump({"history": history}, file, indent=2)

        if current_metric >= best_metric:
            best_metric = current_metric
            save_checkpoint(
                output_dir / "best.pth",
                model,
                optimizer,
                epoch + 1,
                best_metric,
                config,
            )
        save_checkpoint(
            output_dir / "last.pth",
            model,
            optimizer,
            epoch + 1,
            best_metric,
            config,
        )

        print(
            f"epoch {epoch + 1:03d}/{config.epochs} | lr {learning_rate:.6g} | "
            f"train acc {train_metrics['accuracy']:.2f} | "
            f"{config.selection_split} acc {selection_metrics['accuracy']:.2f} | "
            f"best {best_metric:.2f}"
        )


def main():
    config = parse_args()
    if not torch.cuda.is_available() and config.device.startswith("cuda"):
        config.device = "cpu"
    config.freeze_backbone = not config.unfreeze_backbone
    config.num_class = config.num_classes
    set_seed(config.seed)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "args.json").open("w", encoding="utf-8") as file:
        json.dump(vars(config), file, indent=2)

    concept_list = load_concept_bank(config.concept_file)
    class_concepts = load_class_concepts(config.class_concept_file)
    if class_concepts is None and not config.disable_concept_loss:
        raise ValueError(
            "Provide --class-concept-file or use --disable-concept-loss."
        )

    loaders = build_dataloaders(
        data_root=config.data_root,
        batch_size=config.batch_size,
        eval_batch_size=config.eval_batch_size,
        num_workers=config.num_workers,
        image_size=config.image_size,
        class_concepts=class_concepts,
        vertical_flip=config.vertical_flip,
    )
    if config.selection_split not in loaders:
        raise ValueError(f"Selection split is unavailable: {config.selection_split}")
    train_classes = loaders["train"].dataset.classes
    for split, loader in loaders.items():
        if len(loader.dataset.classes) != config.num_classes:
            raise ValueError(
                f"{split} contains {len(loader.dataset.classes)} classes, "
                f"but --num-classes is {config.num_classes}."
            )
        if loader.dataset.classes != train_classes:
            raise ValueError(
                f"Class names or ordering in {split} do not match the training split."
            )

    model = build_model(config, concept_list)
    if class_concepts is not None and class_concepts.shape[1] != model.num_concepts:
        raise ValueError(
            f"Class-concept width ({class_concepts.shape[1]}) does not match "
            f"model concepts ({model.num_concepts})."
        )

    print("use model:", config.model)
    print("use backbone:", config.backbone)
    print(
        "num of trainable params:",
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
    )
    train_net(model, loaders, config)


if __name__ == "__main__":
    main()
