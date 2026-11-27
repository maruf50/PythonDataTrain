import argparse
import os
import yaml
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from models.baseline import RetinalModel
from datasets.retinal_dataset import RetinalDataset
from training.losses import MaskedBCEWithLogitsLoss
from evaluation.metrics import evaluate_retinal_predictions


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for images, targets in dataloader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(dataloader.dataset)


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, target_names, threshold=0.5):
    model.eval()
    running_loss = 0.0
    all_targets, all_probs = [], []

    for images, targets in dataloader:
        images = images.to(device)
        targets = targets.to(device)

        logits = model(images)
        loss = criterion(logits, targets)
        running_loss += loss.item() * images.size(0)

        all_targets.append(targets.cpu().numpy())
        all_probs.append(torch.sigmoid(logits).cpu().numpy())

    val_loss = running_loss / len(dataloader.dataset)
    metrics = evaluate_retinal_predictions(
        y_true=np.vstack(all_targets),
        y_probs=np.vstack(all_probs),
        disease_names=target_names,
        threshold=threshold,
    )
    return val_loss, metrics


def main():
    parser = argparse.ArgumentParser(description="Simple Retinal Image Training")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["data"].get("random_seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() and cfg["training"].get("device") == "cuda" else "cpu")
    print(f"Using device: {device}")

    csv_path = cfg["data"]["csv_path"]
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Cleaned CSV not found at: {csv_path}. Run datasets/prepare_data.py first.")

    df = pd.read_csv(csv_path)
    target_cols = cfg["data"]["target_columns"]
    train_df, val_df = train_test_split(
        df,
        test_size=cfg["data"].get("val_split", 0.2),
        random_state=cfg["data"].get("random_seed", 42),
    )
    print(f"Train samples: {len(train_df)} | Val samples: {len(val_df)}")

    img_dir = cfg["data"]["image_dir"]
    id_col = cfg["data"].get("id_column", "ID")
    img_ext = cfg["data"].get("image_extension", ".png")
    batch_size = cfg["training"]["batch_size"]
    num_workers = cfg["training"].get("num_workers", 0)

    train_loader = DataLoader(
        RetinalDataset(train_df, img_dir, target_cols, id_col, img_ext),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        RetinalDataset(val_df, img_dir, target_cols, id_col, img_ext),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = RetinalModel(
        num_classes=len(target_cols),
        pretrained=cfg["model"].get("pretrained", True),
    ).to(device)

    criterion = MaskedBCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["learning_rate"]))

    epochs = cfg["training"]["epochs"]
    checkpoint_dir = cfg["training"]["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
            target_cols,
            threshold=cfg["training"].get("decision_threshold", 0.5),
        )

        macro = metrics["Macro_Average"]
        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Macro AUROC: {macro['AUROC']:.4f} | Macro AUPRC: {macro['AUPRC']:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(checkpoint_dir, "best_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"  Saved best model -> {save_path}")


if __name__ == "__main__":
    main()
