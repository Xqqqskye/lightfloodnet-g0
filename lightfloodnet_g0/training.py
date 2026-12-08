"""Training and validation for G0."""

import hashlib
import json
import random
import time

import numpy as np
import pandas as pd
import torch

from .data import SPLIT_REGIONS, TrainingCrops, find_pairs, training_loader
from .evaluation import evaluate, iter_samples, water_bins
from .losses import focal_tversky
from .model import G0, LightFloodNet, count_parameters, load_g0


def initialized_model(seed: int) -> G0:
    # The original experiment shared the baseline's randomly initialized layers.
    torch.manual_seed(seed)
    base = LightFloodNet().state_dict()
    torch.manual_seed(seed)
    model = G0()
    state = model.state_dict()
    for key, value in base.items():
        if key in state and state[key].shape == value.shape:
            state[key] = value
    model.load_state_dict(state)
    return model


def train(args, device: torch.device):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    splits = {split: find_pairs(args.data_root, split) for split in SPLIT_REGIONS}
    args.output.mkdir(parents=True, exist_ok=False)
    for split, pairs in splits.items():
        # Relative names make split manifests portable and avoid publishing machine paths.
        names = [(image.name, label.name) for image, label in pairs]
        pd.DataFrame(names, columns=["image", "label"]).to_csv(
            args.output / f"{split}_manifest.csv", index=False)

    dataset = TrainingCrops(splits["train"], args.crop_size, args.center_probability)
    loader = training_loader(dataset, args.batch_size, args.workers, args.seed, device)
    validation = list(iter_samples(splits["val"]))
    model = initialized_model(args.seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    settings = dict(seed=args.seed, device=str(device), torch=str(torch.__version__),
                    parameters=count_parameters(model), train_chips=len(dataset),
                    excluded_training=dataset.excluded, max_epochs=args.epochs,
                    validation_chips=len(validation), test_chips=len(splits["test"]),
                    batch_size=args.batch_size, workers=args.workers,
                    learning_rate=args.lr, weight_decay=1e-4, patience=args.patience,
                    optimizer="AdamW", scheduler="CosineAnnealingLR",
                    crop_size=args.crop_size, center_probability=args.center_probability,
                    selection="validation macro per-image IoU without TTA", test_tta=True)
    settings_file = args.output / "settings.json"
    settings_file.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    checkpoint = args.output / "best_macro_iou.pth"
    best_score, stale = -np.inf, 0
    history = []
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        skipped_steps = 0
        for x, y in loader:
            if not (y >= 0).any():
                continue
            x, y = x.to(device, non_blocking=amp), y.to(device, non_blocking=amp)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(x)
            loss = focal_tversky(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss at epoch {epoch}")
            old_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            skipped_steps += int(scaler.get_scale() < old_scale)
            losses.append(float(loss.detach()))
        if not losses:
            raise RuntimeError("No valid training pixels in this epoch")
        scheduler.step()
        frame = evaluate(model, validation, device, use_tta=False)
        score = float(frame.iou.mean())
        if not np.isfinite(score):
            raise RuntimeError("No defined validation IoU values")
        row = dict(epoch=epoch, train_loss=float(np.mean(losses)), val_macro_iou=score,
                   val_boundary_f1_2px=float(frame.boundary_f1_2px.mean()),
                   skipped_amp_steps=skipped_steps, seconds=time.monotonic() - started)
        history.append(row)
        pd.DataFrame(history).to_csv(args.output / "history.csv", index=False)
        print(json.dumps(row), flush=True)
        if score > best_score:
            best_score, stale = score, 0
            settings.update(best_epoch=epoch, best_validation_macro_iou=score)
            torch.save(model.state_dict(), checkpoint)
            frame.to_csv(args.output / "validation_per_chip.csv", index=False)
            water_bins(frame).to_csv(args.output / "validation_water_bins.csv", index=False)
        else:
            stale += 1
        if epoch >= 10 and stale >= args.patience:
            break

    settings.update(epochs_completed=len(history), elapsed_seconds=time.monotonic() - started)
    settings["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    settings_file.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    test_dir = args.output / "test"
    test_dir.mkdir()
    model = load_g0(checkpoint, device)
    evaluate(model, iter_samples(splits["test"]), device, use_tta=True, output=test_dir,
             save_masks=True)
