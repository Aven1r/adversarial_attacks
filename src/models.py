import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler
from torchvision import models
from tqdm.auto import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def CBR(in_ch, out_ch, k=3, s=1, p=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class BaselineCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            CBR(3, 64),
            CBR(64, 64),
            nn.MaxPool2d(2),  # 16x16
            CBR(64, 128),
            CBR(128, 128),
            nn.MaxPool2d(2),  # 8x8
            CBR(128, 256),
            CBR(256, 256),  # 8x8
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, num_classes))

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def mobilenet_head(num_classes: int, freeze_backbone: bool = True):
    """
    MobileNetV3-Small.
    """
    try:
        mdl = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.DEFAULT
        )
    except:
        mdl = models.mobilenet_v3_small(weights=None)
    if freeze_backbone:
        for p in mdl.features.parameters():
            p.requires_grad = False
    in_feats = mdl.classifier[-1].in_features
    mdl.classifier[-1] = nn.Linear(in_feats, num_classes)
    return mdl


@torch.no_grad()
def evaluate_model(model, loader, criterion):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = criterion(logits, y)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        loss_sum += loss.item() * y.size(0)
        total += y.size(0)

    return {"loss": loss_sum / total, "acc": 100.0 * correct / total}


def train_model(model, train_ld, val_ld, epochs=5, lr=3e-3, weight_decay=0.0):
    model.to(DEVICE)
    model.to(memory_format=torch.channels_last)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    steps_per_epoch = len(train_ld)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps_per_epoch * epochs
    )

    scaler = GradScaler(enabled=True, device=DEVICE)
    best = {"val_acc": -1.0, "state": None}

    for ep in range(1, epochs + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0

        pbar = tqdm(train_ld, desc=f"Epoch {ep}/{epochs}")
        for x, y in pbar:
            x = x.to(DEVICE, non_blocking=True).contiguous(
                memory_format=torch.channels_last
            )
            y = y.to(DEVICE, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            logits = model(x)
            loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()

            with torch.no_grad():
                preds = logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                bs = y.size(0)
                total += bs
                loss_sum += loss.item() * bs

            pbar.set_postfix(
                loss=f"{loss_sum/total:.4f}",
                acc=f"{100.0*correct/total:.2f}%",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )

        tr = {"loss": loss_sum / total, "acc": 100.0 * correct / total}

        model.eval()
        v_total, v_correct, v_loss_sum = 0, 0, 0.0
        with torch.no_grad():
            for x, y in val_ld:
                x = x.to(DEVICE, non_blocking=True).contiguous(
                    memory_format=torch.channels_last
                )
                y = y.to(DEVICE, non_blocking=True)
                logits = model(x)
                v_loss = criterion(logits, y)
                preds = logits.argmax(dim=1)
                v_correct += (preds == y).sum().item()
                bs = y.size(0)
                v_total += bs
                v_loss_sum += v_loss.item() * bs
        val = {"loss": v_loss_sum / v_total, "acc": 100.0 * v_correct / v_total}

        print(
            f"Epoch {ep:02d}: train loss {tr['loss']:.4f} acc {tr['acc']:.2f}% | "
            f"val loss {val['loss']:.4f} acc {val['acc']:.2f}%"
        )

        if val["acc"] > best["val_acc"]:
            best["val_acc"] = val["acc"]

            best["state"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best["state"] is not None:
        model.load_state_dict(best["state"])

    return {"best_val_acc": round(best["val_acc"], 2)}
