"""Testeaza pe split-ul de test un model antrenat cu src/train.py.

    python -m src.evaluate --configs audio_only video_only av_att
    python -m src.evaluate --configs av_att --model last          # ultima epoca, nu cea mai buna
    python -m src.evaluate --configs av_att --checkpoint cale/model.pt   # doar afisare

Rezultatele se adauga in runs/<experiment>/<configuratie>/seed_<seed>/:
    test_results.json     cate o intrare pentru `best` si `last`, cu metricile pe test
                          (si pe validare, pentru comparatie): acuratete, cost, acuratete
                          pe secundele cu eveniment / pe fundal, medie si acuratete pe clase
    confusion_matrix.png  matricea de confuzie pe test (pentru `best`)
    predictions_<model>.npz   predictiile, etichetele si probabilitatile per segment
Apoi se actualizeaza graficele (linia de test pe loss.png / accuracy.png, test_accuracy.png).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src import config
from src.checkpoint import load_weights
from src.data import BACKGROUND_ID, CLASS_NAMES, NUM_CLASSES, build_dataloaders
from src.engine import build_loss, evaluate
from src.models import DISPLAY_NAMES, MODELS, build_model
from src.plotting import TEST_RESULTS_FILE, confusion_matrix, plot_confusion_matrix, plot_experiment


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", nargs="+", choices=list(MODELS), required=True)
    p.add_argument("--experiment", default="baseline")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--model", choices=["best", "last"], default="best")
    p.add_argument("--runs-dir", type=Path, default=config.RUNS_DIR)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--checkpoint", type=Path, help="un model din afara runs/ (rezultatul doar se afiseaza)")
    return p.parse_args()


def segment_metrics(labels: np.ndarray, preds: np.ndarray) -> dict:
    """Metrici la nivel de segment de 1 s."""
    y, p = labels.ravel(), preds.ravel()
    event = y != BACKGROUND_ID
    per_class = {CLASS_NAMES[c]: float((p[y == c] == c).mean()) if (y == c).any() else None
                 for c in range(NUM_CLASSES)}
    return {
        "accuracy": float((y == p).mean()),
        "accuracy_event_segments": float((y[event] == p[event]).mean()),
        "accuracy_background_segments": float((y[~event] == p[~event]).mean()),
        "mean_class_accuracy": float(np.mean([v for v in per_class.values() if v is not None])),
        "per_class_accuracy": per_class,
        "n_segments": int(y.size),
    }


def evaluate_checkpoint(name: str, checkpoint: Path, batch_size: int, device: torch.device) -> dict:
    model = build_model(name).to(device)
    ckpt = load_weights(checkpoint, model, device)
    params = ckpt.get("args", {}).get("params", {})
    loss_fn = build_loss(params.get("loss", "ave"))
    loaders = build_dataloaders(modality=model.modality, batch_size=batch_size, augment=False,
                                normalize=params.get("normalize", False), splits=("val", "test"))
    out = {"checkpoint": checkpoint.name, "epoch": ckpt.get("epoch")}
    for split in ("val", "test"):
        r = evaluate(model, loaders[split], loss_fn, device, return_predictions=True)
        metrics = segment_metrics(r["labels"], r["preds"])
        metrics["loss"] = r["loss"]
        out[split] = metrics
        if split == "test":
            out["_raw"] = r
        print(f"[{name}] {split:4s}: acuratete {metrics['accuracy']:.4f} | cost {r['loss']:.4f} | "
              f"eveniment {metrics['accuracy_event_segments']:.4f} | "
              f"fundal {metrics['accuracy_background_segments']:.4f} | "
              f"medie pe clase {metrics['mean_class_accuracy']:.4f}")
    return out


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    experiment_dir = args.runs_dir / args.experiment
    for name in args.configs:
        run_dir = experiment_dir / name / f"seed_{args.seed}"
        checkpoint = args.checkpoint or run_dir / f"{args.model}.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"{checkpoint} nu exista; antreneaza mai intai cu src.train")
        result = evaluate_checkpoint(name, checkpoint, args.batch_size, device)
        raw = result.pop("_raw")
        if args.checkpoint:
            continue

        path = run_dir / TEST_RESULTS_FILE
        results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        results[args.model] = result
        path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        cm = confusion_matrix(raw["labels"], raw["preds"], NUM_CLASSES)
        np.savez_compressed(run_dir / f"predictions_{args.model}.npz", preds=raw["preds"],
                            labels=raw["labels"], probs=raw["probs"].astype(np.float16), cm=cm)
        if args.model == "best":
            plot_confusion_matrix(cm, CLASS_NAMES, run_dir / "confusion_matrix.png",
                                  f"Matrice de confuzie (test) - {DISPLAY_NAMES[name]}")
        print(f"  -> {path}")

    if not args.checkpoint:
        plot_experiment(experiment_dir, args.seed)


if __name__ == "__main__":
    main()
