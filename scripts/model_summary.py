"""Creeaza modelele si afiseaza, strat cu strat, forma iesirii si numarul de parametri.

    python -m scripts.model_summary                 # toate cele 3 modele
    python -m scripts.model_summary --model av_att

Ruleaza un forward pe un batch aleator (B=2) si verifica forma iesirii (B, 10, 29).
"""
import argparse

import torch

from src import config
from src.data import NUM_CLASSES
from src.models import MODELS, build_model, count_parameters


def summarize(name: str, batch: int = 2):
    model = build_model(name).eval()
    rows = []

    def hook(module, _inp, out):
        out = out[0] if isinstance(out, tuple) else out
        n = sum(p.numel() for p in module.parameters(recurse=False))
        rows.append((module._name, type(module).__name__, tuple(out.shape), n))

    handles = []
    for mod_name, module in model.named_modules():
        if mod_name and not list(module.children()):
            module._name = mod_name
            handles.append(module.register_forward_hook(hook))

    audio = torch.randn(batch, config.NUM_SEGMENTS, config.AUDIO_DIM)
    video = torch.randn(batch, config.NUM_SEGMENTS, *config.VIDEO_SHAPE)
    with torch.no_grad():
        out = model(audio if model.modality != "video" else None,
                    video if model.modality != "audio" else None)
    for h in handles:
        h.remove()

    print("=" * 78 + f"\n{name}  ({type(model).__name__}, intrare: {model.modality})\n" + "=" * 78)
    print(f"{'strat':16s} {'tip':10s} {'forma iesirii':>22s} {'parametri':>12s}")
    seen = set()
    for layer, kind, shape, n in rows:  # straturile apelate de mai multe ori apar o data cu parametri
        print(f"{layer:16s} {kind:10s} {str(shape):>22s} {(n if layer not in seen else 0):>12,}")
        seen.add(layer)
    print(f"{'total':16s} {'':10s} {str(tuple(out.shape)):>22s} {count_parameters(model):>12,}")
    assert out.shape == (batch, config.NUM_SEGMENTS, NUM_CLASSES), out.shape
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS) + ["all"], default="all")
    args = p.parse_args()
    for name in (MODELS if args.model == "all" else [args.model]):
        summarize(name)


if __name__ == "__main__":
    main()
