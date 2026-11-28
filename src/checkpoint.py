"""Salvarea si incarcarea progresului antrenarii, pentru reluare exacta.

Un checkpoint complet (best.pt / last.pt) contine:
    model_state       ponderile retelei
    optimizer_state   starea optimizatorului (pentru Adam: momentele m si v, pasul)
    scheduler_state   starea scheduler-ului (pasul curent, lr curent)
    epoch             ultima epoca terminata (reluarea porneste de la epoch + 1)
    best              cea mai buna valoare pe validare si epoca ei
    history           curbele de cost/acuratete pana acum (graficele continua dupa reluare)
    rng_state         starea generatoarelor Python, NumPy, PyTorch CPU si CUDA
                      -> dupa reluare, amestecarea datelor si augmentarea continua
                         exact ca intr-o rulare neintrerupta
    args              hiperparametrii si setarile datelor (model, loss, normalizare ...)

Fisierul se scrie intai temporar si apoi se redenumeste, ca o intrerupere in timpul
salvarii sa nu strice checkpoint-ul anterior.
"""
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def get_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def save_checkpoint(path: Path, model: nn.Module, optimizer=None, scheduler=None,
                    epoch: int = -1, best: dict | None = None, history: dict | None = None,
                    args: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "best": best or {},
        "history": history or {},
        "rng_state": get_rng_state(),
        "args": args or {},
        "torch_version": torch.__version__,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path: Path, model: nn.Module, optimizer=None, scheduler=None,
                    device: torch.device | str = "cpu", restore_rng: bool = True) -> dict:
    """Incarca un checkpoint complet in obiectele date si il intoarce (epoch, history ...)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler is not None and ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    if restore_rng and ckpt.get("rng_state"):
        set_rng_state(ckpt["rng_state"])
    return ckpt


def load_weights(path: Path, model: nn.Module, device: torch.device | str = "cpu") -> dict:
    """Incarca doar ponderile, dintr-un checkpoint complet sau dintr-un `state_dict` simplu.

    Intoarce checkpoint-ul complet, sau {} pentru un `state_dict` simplu.
    """
    obj = torch.load(path, map_location=device, weights_only=False)
    if isinstance(obj, dict) and "model_state" in obj:
        model.load_state_dict(obj["model_state"])
        return obj
    model.load_state_dict(obj)
    return {}
