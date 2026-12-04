"""Train the two-channel heart/thorax U-Net on FOCUS (GPU, AMP).

    python -m ml.train_heart [--size 384] [--epochs 150] [--batch-size 8]

Loss: BCE + soft Dice computed per channel and averaged (so the small heart counts as much as the thorax).
Adam, ReduceLROnPlateau, early stopping on mean validation Dice (heart and thorax).
Writes (outputs/): heart_unet_best.pth (gitignored), heart_training_history.csv, heart_training_summary.json,
heart_training_curves.png. With --tag the files get a suffix (used for the input-size ablation).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from ml.focus import SPLIT_PATH, load_split  # noqa: E402
from ml.heart import CHANNELS, FocusDataset  # noqa: E402
from ml.metrics import dice_per_sample, iou_per_sample, soft_dice_loss  # noqa: E402
from ml.model import UNet  # noqa: E402
from ml.train import set_seed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def heart_loss(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, masks)
    dice = sum(soft_dice_loss(logits[:, c:c + 1].float(), masks[:, c:c + 1]) for c in range(logits.shape[1]))
    return bce + dice / logits.shape[1]


def run_epoch(model, loader, device, optimizer=None, scaler=None):
    """Returns (loss, {channel: dice}, {channel: iou})."""
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0
    dices = {c: [] for c in CHANNELS}
    ious = {c: [] for c in CHANNELS}
    for images, masks in loader:
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(images)
            loss = heart_loss(logits, masks)
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total += loss.item() * len(images)
        n += len(images)
        lg = logits.detach().float()
        for i, c in enumerate(CHANNELS):
            dices[c].append(dice_per_sample(lg[:, i:i + 1], masks[:, i:i + 1]).cpu())
            ious[c].append(iou_per_sample(lg[:, i:i + 1], masks[:, i:i + 1]).cpu())
    d = {c: float(torch.nanmean(torch.cat(v))) for c, v in dices.items()}
    u = {c: float(torch.nanmean(torch.cat(v))) for c, v in ious.items()}
    return total / n, d, u


def plot_history(h: pd.DataFrame, path: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    a.plot(h.epoch, h.train_loss, label="train", color="#1f77b4")
    a.plot(h.epoch, h.val_loss, label="validation", color="#ff7f0e")
    a.set_title("Loss (BCE + per-channel soft Dice)")
    a.set_xlabel("epoch")
    a.legend()
    b.plot(h.epoch, h.val_dice_cardiac, label="val Dice heart", color="#d62728")
    b.plot(h.epoch, h.val_dice_thorax, label="val Dice thorax", color="#2ca02c")
    b.plot(h.epoch, h.val_dice_mean, label="val Dice mean", color="black", linestyle="--")
    best = h.val_dice_mean.idxmax()
    b.scatter([h.epoch[best]], [h.val_dice_mean[best]], color="black", zorder=5,
              label=f"best mean {h.val_dice_mean[best]:.4f} (epoch {h.epoch[best]})")
    b.set_ylim(0.5, 1)
    b.set_xlabel("epoch")
    b.set_title("Validation Dice")
    b.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _256px")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"Device: {device} ({device_name})")
    split = load_split()
    t0 = time.time()
    train_ds = FocusDataset(split[split.split == "train"], args.size, train=True, seed=args.seed)
    val_ds = FocusDataset(split[split.split == "val"], args.size)
    print(f"Loaded train={len(train_ds)} val={len(val_ds)} in {time.time() - t0:.1f}s "
          f"(test split of {int((split.split == 'test').sum())} images is held out)")

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g, drop_last=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = UNet(out_channels=2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=8)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    ckpt_path = OUT / f"heart_unet_best{args.tag}.pth"

    history, best, best_epoch, stale, start = [], -1.0, 0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        e0 = time.time()
        train_ds.set_epoch(epoch)
        tr_loss, tr_d, _ = run_epoch(model, train_loader, device, optimizer, scaler)
        with torch.no_grad():
            va_loss, va_d, va_u = run_epoch(model, val_loader, device)
        mean_d = (va_d["cardiac"] + va_d["thorax"]) / 2
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(mean_d)
        history.append({"epoch": epoch, "lr": lr, "train_loss": tr_loss, "val_loss": va_loss,
                        "train_dice_cardiac": tr_d["cardiac"], "train_dice_thorax": tr_d["thorax"],
                        "val_dice_cardiac": va_d["cardiac"], "val_dice_thorax": va_d["thorax"],
                        "val_dice_mean": mean_d, "val_iou_cardiac": va_u["cardiac"],
                        "val_iou_thorax": va_u["thorax"], "seconds": round(time.time() - e0, 1)})
        improved = mean_d > best
        if improved:
            best, best_epoch, stale = mean_d, epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "architecture": "UNet(base=32, in=1, out=2)",
                        "channels": list(CHANNELS), "image_size": args.size, "normalization": "grayscale / 255",
                        "epoch": epoch, "best_val_dice_mean": mean_d, "val_dice": va_d, "seed": args.seed,
                        "split_file": SPLIT_PATH.name}, ckpt_path)
        else:
            stale += 1
        print(f"epoch {epoch:3d} | lr {lr:.1e} | train {tr_loss:.4f} | val {va_loss:.4f} "
              f"heart {va_d['cardiac']:.4f} thorax {va_d['thorax']:.4f} mean {mean_d:.4f} | "
              f"{time.time() - e0:.0f}s" + ("  *best*" if improved else ""), flush=True)
        pd.DataFrame(history).to_csv(OUT / f"heart_training_history{args.tag}.csv", index=False)
        if stale >= args.patience:
            print(f"Early stopping: no improvement for {args.patience} epochs.")
            break

    h = pd.DataFrame(history)
    plot_history(h, OUT / f"heart_training_curves{args.tag}.png")
    b = h.loc[h.val_dice_mean.idxmax()]
    summary = {
        "model": "U-Net (base 32), 2 sigmoid channels: heart, thorax", "parameters": n_params,
        "image_size": args.size, "batch_size": args.batch_size, "optimizer": "Adam", "initial_lr": args.lr,
        "lr_schedule": "ReduceLROnPlateau(max mean val Dice, factor 0.5, patience 8)",
        "loss": "BCE + per-channel soft Dice", "amp": device.type == "cuda",
        "augmentation": "hflip, rotation +-15 deg, scale 0.9-1.1, brightness/contrast",
        "early_stopping_patience": args.patience, "seed": args.seed, "device": device_name,
        "train_images": len(train_ds), "val_images": len(val_ds), "epochs_run": len(h), "best_epoch": best_epoch,
        "best_val_dice_mean": round(best, 4), "best_val_dice_cardiac": round(float(b.val_dice_cardiac), 4),
        "best_val_dice_thorax": round(float(b.val_dice_thorax), 4),
        "training_minutes": round((time.time() - start) / 60, 1),
        "note": "Validation Dice at network resolution. Held-out test results come from ml/evaluate_heart.py.",
    }
    (OUT / f"heart_training_summary{args.tag}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
