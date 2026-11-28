"""Antreneaza configuratiile audio only, video only si A+V+att.

    python -m src.train --configs audio_only video_only av_att
    python -m src.train --configs av_att --resume                          # continua last.pt
    python -m src.train --configs av_att --resume --epochs 400             # prelungeste
    python -m src.train --configs av_att --overwrite                       # o ia de la capat

Pentru fiecare configuratie se scrie in runs/<experiment>/<configuratie>/seed_<seed>/:
    best.pt        checkpoint complet la cea mai buna acuratete pe validare
    last.pt        checkpoint complet dupa ultima epoca (pentru --resume)
    history.json   cost si acuratete pe train/validare, lr, durata - pe epoci
    results.json   parametrii folositi si cel mai bun rezultat pe validare
    train.log      jurnalul rularii
    loss.png, accuracy.png   evolutia costului / acuratetii pe train si validare
La final: graficele comparative in runs/<experiment>/.
Testarea se face separat, cu src/evaluate.py.

Un checkpoint complet contine ponderile, starea optimizatorului si a scheduler-ului,
epoca, cel mai bun rezultat, istoricul si starea generatoarelor aleatoare (vezi
src/checkpoint.py), asa ca --resume continua exact ca o rulare neintrerupta.
"""
import argparse
import json
import logging
import time
from dataclasses import asdict, fields
from pathlib import Path

import torch
from torch.optim.lr_scheduler import StepLR

from src import config
from src.checkpoint import load_checkpoint, save_checkpoint
from src.data import build_dataloaders
from src.engine import LOSSES, build_loss, evaluate, set_seed, train_one_epoch
from src.models import MODELS, build_model, count_parameters
from src.plotting import HISTORY_FILE, plot_experiment, plot_run

LOG = logging.getLogger("train")
HISTORY_KEYS = ("epochs", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr", "time")
# Setari care nu se pot schimba la --resume (restul, de ex. --epochs, da).
FROZEN_ON_RESUME = ("batch_size", "learning_rate", "weight_decay", "lr_step_size", "lr_gamma",
                    "loss", "normalize", "augment", "seed")


def parse_args() -> argparse.Namespace:
    defaults = config.TrainingParams()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", nargs="+", choices=list(MODELS), required=True)
    p.add_argument("--experiment", default="baseline", help="subfolderul din runs/")
    p.add_argument("--runs-dir", type=Path, default=config.RUNS_DIR)
    p.add_argument("--resume", action="store_true", help="continua din last.pt")
    p.add_argument("--overwrite", action="store_true", help="inlocuieste o rulare existenta")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--plot-every", type=int, default=10, help="actualizeaza graficele la N epoci")
    for f in fields(config.TrainingParams):
        value = getattr(defaults, f.name)
        flag = f"--{f.name.replace('_', '-')}"
        if isinstance(value, bool):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=value)
        elif f.name == "loss":
            p.add_argument(flag, choices=LOSSES, default=value)
        else:
            p.add_argument(flag, type=type(value), default=value)
    args = p.parse_args()
    if args.resume and args.overwrite:
        p.error("--resume si --overwrite nu se folosesc impreuna")
    return args


def attach_log_file(run_dir: Path) -> logging.Handler:
    handler = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    LOG.addHandler(handler)
    return handler


def train_configuration(name: str, params: config.TrainingParams, run_dir: Path, resume: bool,
                        device: torch.device, num_workers: int, plot_every: int) -> dict:
    """Antreneaza o configuratie si intoarce cel mai bun rezultat pe validare."""
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    set_seed(params.seed)
    model = build_model(name).to(device)
    loaders = build_dataloaders(
        modality=model.modality, batch_size=params.batch_size, augment=params.augment,
        normalize=params.normalize, num_workers=num_workers, splits=("train", "val"))
    loss_fn = build_loss(params.loss)
    optimizer = torch.optim.Adam(model.parameters(), lr=params.learning_rate,
                                 weight_decay=params.weight_decay)
    scheduler = StepLR(optimizer, step_size=params.lr_step_size, gamma=params.lr_gamma)

    history = {k: [] for k in HISTORY_KEYS}
    best = {"best_val_accuracy": -1.0, "best_val_loss": None, "best_epoch": -1}
    start_epoch = 0
    if resume:
        ckpt = load_checkpoint(last_path, model, optimizer, scheduler, device, restore_rng=True)
        start_epoch, history, best = ckpt["epoch"] + 1, ckpt["history"], ckpt["best"]
        LOG.info(f"[{name}] reluare din {last_path} de la epoca {start_epoch}")

    LOG.info(f"[{name}] {count_parameters(model):,} parametri | train {len(loaders['train'].dataset)} "
             f"clipuri, val {len(loaders['val'].dataset)} | {device}")
    meta = {"config": name, "params": asdict(params)}
    for epoch in range(start_epoch, params.epochs):
        start = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train = train_one_epoch(model, loaders["train"], optimizer, loss_fn, device, scheduler=scheduler)
        val = {"loss": None, "acc": None}
        if epoch % params.val_every == 0 or epoch == params.epochs - 1:
            val = evaluate(model, loaders["val"], loss_fn, device)
        for k, v in zip(HISTORY_KEYS, (epoch, train["loss"], train["acc"], val["loss"], val["acc"],
                                       lr, time.time() - start)):
            history[k].append(v)

        message = f"[{name}] epoca {epoch:3d} | train cost {train['loss']:.4f} acc {train['acc']:.4f}"
        if val["acc"] is not None:
            message += f" | val cost {val['loss']:.4f} acc {val['acc']:.4f}"
            if val["acc"] > best["best_val_accuracy"]:
                best = {"best_val_accuracy": val["acc"], "best_val_loss": val["loss"], "best_epoch": epoch}
                save_checkpoint(best_path, model, optimizer, scheduler, epoch, best, history, meta)
                message += " | cel mai bun"
        LOG.info(message + f" | lr {lr:.0e} | {time.time() - start:.1f}s")

        save_checkpoint(last_path, model, optimizer, scheduler, epoch, best, history, meta)
        (run_dir / HISTORY_FILE).write_text(json.dumps(history, indent=2), encoding="utf-8")
        if (epoch + 1) % plot_every == 0:
            plot_run(history, name, run_dir, best_epoch=best["best_epoch"])

    plot_run(history, name, run_dir, best_epoch=best["best_epoch"])
    return best


def prepare_run_dir(run_dir: Path, resume: bool, overwrite: bool) -> None:
    exists = (run_dir / "last.pt").exists()
    if resume and not exists:
        raise FileNotFoundError(f"{run_dir / 'last.pt'} nu exista: nu am ce relua")
    if exists and not resume and not overwrite:
        raise FileExistsError(f"{run_dir} contine deja o rulare: foloseste --resume sau --overwrite")
    if overwrite:
        for f in run_dir.glob("*"):
            if f.is_file():
                f.unlink()
    run_dir.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    params = config.TrainingParams(**{f.name: getattr(args, f.name) for f in fields(config.TrainingParams)})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    experiment_dir = args.runs_dir / args.experiment

    for name in args.configs:
        run_dir = experiment_dir / name / f"seed_{params.seed}"
        prepare_run_dir(run_dir, args.resume, args.overwrite)
        run_params = params
        if args.resume:  # setarile de antrenare vin din checkpoint; doar --epochs se poate schimba
            saved = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
            saved = saved["args"]["params"]
            run_params = config.TrainingParams(**{**saved, "epochs": params.epochs,
                                                  "val_every": params.val_every})
            changed = [k for k in FROZEN_ON_RESUME if getattr(params, k) != saved[k]]
            if changed:
                logging.warning(f"[{name}] la reluare se pastreaza din checkpoint: {changed}")
        handler = attach_log_file(run_dir)
        try:
            results = train_configuration(name, run_params, run_dir, args.resume, device,
                                          args.num_workers, args.plot_every)
            summary = {"config": name, "params": asdict(run_params), "results": results}
            (run_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            LOG.info(f"[{name}] rezultate: {json.dumps(results)}")
        except KeyboardInterrupt:
            LOG.info(f"[{name}] intrerupt; reia cu --resume (ultimul checkpoint e in {run_dir})")
            raise
        finally:
            LOG.removeHandler(handler)
            handler.close()

    plot_experiment(experiment_dir, params.seed)


if __name__ == "__main__":
    main()
