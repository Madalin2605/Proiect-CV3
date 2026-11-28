"""Pasii comuni tuturor modelelor: functia de cost, o epoca de antrenare, evaluarea
(validare / test) si fixarea seed-ului.

Functiile de cost - modelele intorc logits (B, 10, 29); etichetele sunt (B, 10) cu id-uri:
    "ave" - costul din implementarea originala AVE-ECCV18 (Tian et al.): softmax pe logits,
            apoi MultiLabelSoftMarginLoss fata de eticheta one-hot. Implicit.
    "ce"  - entropia incrucisata standard, pe fiecare secunda (alternativa).
"""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.annotations import NUM_CLASSES

LOSSES = ("ave", "ce")


class AVELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = nn.MultiLabelSoftMarginLoss()

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        target = F.one_hot(labels, NUM_CLASSES).to(probs.dtype)
        return self.criterion(probs.reshape(-1, NUM_CLASSES), target.reshape(-1, NUM_CLASSES))


class SegmentCrossEntropy(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.criterion(logits.reshape(-1, NUM_CLASSES), labels.reshape(-1))


def build_loss(name: str = "ave") -> nn.Module:
    if name == "ave":
        return AVELoss()
    if name == "ce":
        return SegmentCrossEntropy()
    raise ValueError(f"loss necunoscut {name!r}; alege din {LOSSES}")



def set_seed(seed: int, deterministic: bool = True) -> None:
    """Fixeaza toate sursele de aleatoriu (Python, NumPy, PyTorch CPU + GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def _inputs(batch: dict, device: torch.device):
    audio = batch["audio"].to(device, non_blocking=True) if "audio" in batch else None
    video = batch["video"].to(device, non_blocking=True) if "video" in batch else None
    return audio, video, batch["label"].to(device, non_blocking=True)


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                    loss_fn: nn.Module, device: torch.device, scheduler=None,
                    grad_clip: float | None = None) -> dict:
    """Ruleaza o epoca pe train. `scheduler` (daca e dat) avanseaza dupa fiecare batch.

    Intoarce costul mediu (ponderat cu numarul de clipuri) si acuratetea pe segmente.
    """
    model.train()
    total_loss, n_clips, correct, n_segments = 0.0, 0, 0, 0
    for batch in loader:
        audio, video, labels = _inputs(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(audio, video)
        loss = loss_fn(logits, labels)
        loss.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        b = labels.shape[0]
        total_loss += loss.item() * b
        n_clips += b
        correct += (logits.argmax(-1) == labels).sum().item()
        n_segments += labels.numel()
    return {"loss": total_loss / n_clips, "acc": correct / n_segments}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device,
             return_predictions: bool = False) -> dict:
    """Cost si acuratete pe segmente de 1 s; optional predictiile si etichetele (N, 10)."""
    model.eval()
    total_loss, n_clips, correct, n_segments = 0.0, 0, 0, 0
    preds, labels_all, probs_all = [], [], []
    for batch in loader:
        audio, video, labels = _inputs(batch, device)
        logits = model(audio, video)
        b = labels.shape[0]
        total_loss += loss_fn(logits, labels).item() * b
        n_clips += b
        pred = logits.argmax(-1)
        correct += (pred == labels).sum().item()
        n_segments += labels.numel()
        if return_predictions:
            preds.append(pred.cpu())
            labels_all.append(labels.cpu())
            probs_all.append(torch.softmax(logits, -1).cpu())
    out = {"loss": total_loss / n_clips, "acc": correct / n_segments}
    if return_predictions:
        out["preds"] = torch.cat(preds).numpy()
        out["labels"] = torch.cat(labels_all).numpy()
        out["probs"] = torch.cat(probs_all).numpy()
    return out
