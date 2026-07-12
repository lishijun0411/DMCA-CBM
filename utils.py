from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Iterable

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class AverageMeter:
    total: float = 0.0
    count: int = 0

    def update(self, value: float, count: int) -> None:
        self.total += float(value) * int(count)
        self.count += int(count)

    @property
    def average(self) -> float:
        return self.total / max(self.count, 1)


def prediction_metrics(logits: Iterable[torch.Tensor], labels: Iterable[torch.Tensor]) -> Dict[str, float]:
    logits = torch.cat(list(logits), dim=0)
    labels = torch.cat(list(labels), dim=0)
    predictions = logits.argmax(dim=1).cpu().numpy()
    targets = labels.cpu().numpy()
    return {
        "accuracy": float((predictions == targets).mean() * 100.0),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions) * 100.0),
    }


def update_learning_rate(optimizer, base_lr: float, epoch: int, warmup_epochs: int, max_epochs: int) -> float:
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        learning_rate = base_lr * 2.718281828 ** (10.0 * (epoch / warmup_epochs - 1.0))
        if epoch == warmup_epochs:
            learning_rate = base_lr
    else:
        progress = min(max(epoch / max(max_epochs, 1), 0.0), 1.0)
        learning_rate = base_lr * (1.0 - progress) ** 0.9

    for group in optimizer.param_groups:
        group["lr"] = learning_rate * group.get("lr_scale", 1.0)
    return learning_rate
