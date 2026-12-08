"""Command-line entry points for training, evaluation and single-image prediction."""

import argparse
from pathlib import Path

import torch

from .model import load_g0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train G0 from random initialization")
    eval_parser = commands.add_parser("evaluate", help="Evaluate a G0 checkpoint on a geographic split")
    predict_parser = commands.add_parser("predict", help="Predict one VV/VH GeoTIFF")
    for command in (train_parser, eval_parser, predict_parser):
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        command.add_argument("--output", type=Path, required=True)
    for command in (train_parser, eval_parser):
        command.add_argument("--data-root", type=Path, required=True)
    for command in (eval_parser, predict_parser):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--no-tta", action="store_true")
    eval_parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    eval_parser.add_argument("--save-masks", action="store_true")
    predict_parser.add_argument("--input", type=Path, required=True)
    train_parser.add_argument("--epochs", type=int, default=100)
    train_parser.add_argument("--patience", type=int, default=20)
    train_parser.add_argument("--batch-size", type=int, default=8)
    train_parser.add_argument("--workers", type=int, default=2)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--lr", type=float, default=3e-4)
    train_parser.add_argument("--crop-size", type=int, default=256)
    train_parser.add_argument("--center-probability", type=float, default=0.5)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    selected = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(selected if args.device == "auto" else args.device)
    if args.command == "train":
        from .training import train

        if min(args.epochs, args.patience, args.batch_size) < 1 or args.workers < 0:
            parser.error("epochs, patience and batch size must be positive; workers must be nonnegative")
        if not 0 <= args.center_probability <= 1 or args.crop_size < 64 or args.lr <= 0:
            parser.error("expected crop size >=64, center probability in [0, 1] and a positive learning rate")
        train(args, device)
        return

    model = load_g0(args.checkpoint, device)
    if args.command == "evaluate":
        from .data import find_pairs
        from .evaluation import evaluate, iter_samples, summarize

        pairs = find_pairs(args.data_root, args.split)
        args.output.mkdir(parents=True, exist_ok=False)
        frame = evaluate(model, iter_samples(pairs), device, not args.no_tta,
                         args.output, args.save_masks)
        print(summarize(frame).to_string(index=False))
        return

    from .data import read_sar, write_mask
    from .inference import predict_proba

    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    features, valid, profile = read_sar(args.input)
    probability = predict_proba(model, torch.from_numpy(features)[None].to(device), not args.no_tta)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_mask(args.output, probability[0, 1].cpu().numpy() >= 0.5, valid, profile)
    print(args.output)


if __name__ == "__main__":
    main()
