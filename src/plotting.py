"""Graficele rezultatelor de antrenare + validare + testare.

Pentru o rulare (runs/<experiment>/<configuratie>/seed_<seed>/):
    loss.png              costul pe antrenare si validare, pe epoci (+ costul pe test)
    accuracy.png          acuratetea pe antrenare si validare, pe epoci (+ acuratetea pe test)
    confusion_matrix.png  matricea de confuzie pe test (scrisa de src/evaluate.py)
Pentru un experiment (runs/<experiment>/):
    comparison_loss.png, comparison_val_loss.png, comparison_val_accuracy.png
    test_accuracy.png     acuratetea pe test a configuratiilor

Se apeleaza automat din train.py / evaluate.py. Pentru regenerare:
    python -m src.plotting --experiment baseline
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # graficele se salveaza in fisiere, fara fereastra
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from src import config
from src.models import DISPLAY_NAMES, MODELS

DPI = 150
HISTORY_FILE = "history.json"
TEST_RESULTS_FILE = "test_results.json"


def _xy(epochs, values):
    pts = [(e, v) for e, v in zip(epochs, values) if v is not None]
    return [e for e, _ in pts], [v for _, v in pts]


def _save(fig, ax, title, ylabel, path):
    ax.set_title(title)
    ax.set_xlabel("Epoca")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return Path(path)


def plot_run(history: dict, name: str, run_dir: Path, test: dict | None = None,
             best_epoch: int | None = None) -> list[Path]:
    """loss.png si accuracy.png pentru o rulare; testul apare ca linie orizontala."""
    title = DISPLAY_NAMES.get(name, name)
    paths = []
    for key, ylabel, fname, label in (("loss", "Cost", "loss.png", "Functia de cost"),
                                      ("accuracy", "Acuratete", "accuracy.png", "Acuratete pe segmente")):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for split, color, text in (("train", "tab:blue", "antrenare"), ("val", "tab:orange", "validare")):
            x, y = _xy(history["epochs"], history.get(f"{split}_{key}", []))
            if x:
                ax.plot(x, y, color=color, label=text)
        if test and test.get(key) is not None:
            ax.axhline(test[key], color="tab:green", linestyle="--", label=f"test ({test[key]:.4f})")
        if best_epoch is not None and best_epoch >= 0:
            ax.axvline(best_epoch, color="gray", linestyle=":", label=f"cel mai bun (ep. {best_epoch})")
        paths.append(_save(fig, ax, f"{label} - {title}", ylabel, Path(run_dir) / fname))
    return paths


def plot_comparison(histories: dict[str, dict], out_dir: Path) -> list[Path]:
    """Suprapune curbele configuratiilor unui experiment: {configuratie: history}."""
    paths = []
    for key, fname, title, ylabel in (
            ("train_loss", "comparison_loss.png", "Cost pe antrenare", "Cost"),
            ("val_loss", "comparison_val_loss.png", "Cost pe validare", "Cost"),
            ("val_accuracy", "comparison_val_accuracy.png", "Acuratete pe validare", "Acuratete")):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for name, h in histories.items():
            x, y = _xy(h["epochs"], h.get(key, []))
            if x:
                ax.plot(x, y, label=DISPLAY_NAMES.get(name, name))
        paths.append(_save(fig, ax, title, ylabel, Path(out_dir) / fname))
    return paths


def plot_test_bars(results: dict[str, float], path: Path, title: str = "Acuratete pe test") -> Path:
    """Bare cu acuratetea pe test: {configuratie: acuratete}."""
    fig, ax = plt.subplots(figsize=(6, 4))
    names = [DISPLAY_NAMES.get(n, n) for n in results]
    values = list(results.values())
    bars = ax.bar(names, values, color=["tab:blue", "tab:orange", "tab:green", "tab:red"][:len(names)])
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{100 * v:.1f}%", ha="center")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Acuratete")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return Path(path)


def confusion_matrix(labels: np.ndarray, preds: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (labels.ravel(), preds.ravel()), 1)
    return cm


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], path: Path,
                          title: str = "Matrice de confuzie") -> Path:
    """Matricea normalizata pe randuri (fiecare rand = clasa reala, suma 1)."""
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    short = [n.split(",")[0][:18] for n in class_names]
    ax.set_xticks(range(len(short)), short, rotation=90, fontsize=7)
    ax.set_yticks(range(len(short)), short, fontsize=7)
    ax.set_xlabel("Clasa prezisa")
    ax.set_ylabel("Clasa reala")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return Path(path)


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def plot_experiment(experiment_dir: Path, seed: int) -> list[Path]:
    """Regenereaza graficele tuturor rularilor dintr-un experiment + comparatiile."""
    histories, tests, paths = {}, {}, []
    for name in MODELS:
        run_dir = Path(experiment_dir) / name / f"seed_{seed}"
        history = _read(run_dir / HISTORY_FILE)
        if not history:
            continue
        histories[name] = history
        results = _read(run_dir / "results.json") or {}
        test = (_read(run_dir / TEST_RESULTS_FILE) or {}).get("best", {}).get("test")
        if test:
            tests[name] = test["accuracy"]
        paths += plot_run(history, name, run_dir, test=test,
                          best_epoch=results.get("results", {}).get("best_epoch"))
    if histories:
        paths += plot_comparison(histories, experiment_dir)
    if tests:
        paths.append(plot_test_bars(tests, Path(experiment_dir) / "test_accuracy.png"))
    return paths


def main():
    p = argparse.ArgumentParser(description="Regenereaza graficele unui experiment.")
    p.add_argument("--experiment", default="baseline")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--runs-dir", type=Path, default=config.RUNS_DIR)
    args = p.parse_args()
    paths = plot_experiment(args.runs_dir / args.experiment, args.seed)
    if not paths:
        raise SystemExit(f"Nicio rulare in {args.runs_dir / args.experiment}")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
