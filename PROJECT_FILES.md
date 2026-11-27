# Retinal Thesis — Codebase Overview

This document describes each code and configuration file in the project, how they connect, and how to run data cleaning and training.

---

## 1. Configuration

### [configs/config.yaml](file:///e:/MyCodes/Retinal_thesis/configs/config.yaml)
Central YAML configuration read by `training/train.py`:
- **`data`**:
  - `csv_path`: Path to the cleaned labels CSV (`data/processed/train_clean.csv`).
  - `image_dir`: Directory containing fundus images (`data/raw`).
  - `id_column`: Identifier column name (`ID`).
  - `image_extension`: Default image extension (`.png`).
  - `target_columns`: Multi-label targets (`["DR", "ARMD", "ODC"]`).
  - `val_split` / `random_seed`: Validation fraction (`0.2`) and split seed (`42`).
- **`model`**:
  - `num_classes`: Number of independent disease outputs (`3`).
  - `pretrained`: Whether to load `ResNet50_Weights.DEFAULT` (`true`).
- **`training`**:
  - `batch_size` (`16`), `num_workers` (`0`), `epochs` (`10`), `learning_rate` (`0.0001`), `decision_threshold` (`0.5`), `device` (`"cuda"`), `checkpoint_dir` (`"models/checkpoints"`).

---

## 2. Data Preparation & Loading

### [datasets/prepare_data.py](file:///e:/MyCodes/Retinal_thesis/datasets/prepare_data.py)
Standalone data-cleaning script that prepares the dataset before training:
1. Reads `data/raw/train.csv` using only `ID`, `DR`, `ARMD`, and `ODC` (drops all other disease columns).
2. Drops rows with null or duplicate `ID` values.
3. Drops rows where all three target columns are null.
4. Coerces target values to numeric, replaces partial nulls with `-1` (masked unknown), and keeps only valid values in `{0, 1, -1}`.
5. Checks that a corresponding image file (`.png`, `.jpg`, or `.jpeg`) exists in `data/raw/`.
6. Writes the cleaned table to `data/processed/train_clean.csv`.

### [datasets/retinal_dataset.py](file:///e:/MyCodes/Retinal_thesis/datasets/retinal_dataset.py)
Defines `RetinalDataset(torch.utils.data.Dataset)`:
- Accepts a CSV path or `pandas.DataFrame`, image directory, target columns, ID column, and image extension.
- Fills missing target values with `-1.0` so they can be masked during loss calculation.
- Resolves image file paths by ID, opens images as RGB, resizes to `224x224`, converts to tensor, and applies ImageNet normalization.
- `__getitem__` returns `(image, targets)` where `targets` is a `float32` tensor of shape `(3,)`.

---

## 3. Model

### [models/baseline.py](file:///e:/MyCodes/Retinal_thesis/models/baseline.py)
Defines `RetinalModel(nn.Module)`:
- Uses `torchvision.models.resnet50` as the backbone (with optional `ResNet50_Weights.DEFAULT` pretrained weights).
- Replaces `backbone.fc` with `nn.Identity()`.
- Attaches a classification head (`nn.Dropout(0.3)` followed by `nn.Linear(features, num_classes)`).
- `forward(x)` returns raw logits of shape `(batch_size, 3)` (independent sigmoid probabilities are computed downstream with `torch.sigmoid(logits)`).

---

## 4. Loss & Evaluation

### [training/losses.py](file:///e:/MyCodes/Retinal_thesis/training/losses.py)
Defines `MaskedBCEWithLogitsLoss(nn.Module)`:
- Uses `nn.BCEWithLogitsLoss(reduction="none")`.
- Builds a validity mask `(targets >= 0).float()` so unknown labels (`-1`) do not contribute to the loss or gradients.
- Clamps targets to `[0.0, 1.0]` before computing BCE and averages over the count of valid labels when `reduction="mean"`.

### [evaluation/metrics.py](file:///e:/MyCodes/Retinal_thesis/evaluation/metrics.py)
Defines `compute_binary_metrics` and `evaluate_retinal_predictions`:
- Filters out masked/missing labels (`< 0` or `NaN`) independently for each disease.
- Computes per-disease **AUROC**, **AUPRC**, **Sensitivity**, **Specificity**, **FNR** (False-Negative Rate), and class support counts (`Support_Pos`, `Support_Neg`, `Total_Valid`).
- Aggregates **Macro_Average** across all valid diseases.

---

## 5. Training Entry Point

### [training/train.py](file:///e:/MyCodes/Retinal_thesis/training/train.py)
Main training script (`main()`, `train_one_epoch()`, `evaluate()`):
1. Parses `--config` (default: `configs/config.yaml`) and selects `cuda` (if available and configured) or `cpu`.
2. Loads `data/processed/train_clean.csv` and splits it 80/20 into train and validation DataFrames.
3. Wraps both splits in `RetinalDataset` and `DataLoader`.
4. Initializes `RetinalModel`, `MaskedBCEWithLogitsLoss`, and `AdamW`.
5. Runs the epoch loop, prints `Train Loss`, `Val Loss`, `Macro AUROC`, and `Macro AUPRC`, and saves `models/checkpoints/best_model.pth` whenever validation loss improves.

---

## 6. Placeholder Files (Currently Empty)

These files exist in the repository structure for future work and currently contain no code:
- [evaluation/calibration.py](file:///e:/MyCodes/Retinal_thesis/evaluation/calibration.py)
- [adaptation/conservative_tta.py](file:///e:/MyCodes/Retinal_thesis/adaptation/conservative_tta.py)
- [adaptation/entropy_tta.py](file:///e:/MyCodes/Retinal_thesis/adaptation/entropy_tta.py)
- [adaptation/subgroup_calibration.py](file:///e:/MyCodes/Retinal_thesis/adaptation/subgroup_calibration.py)

---

## How to Run

From the project root (`e:\MyCodes\Retinal_thesis`):

1. **Clean the raw data** (generates `data/processed/train_clean.csv`):
   ```powershell
   .venv\Scripts\python.exe datasets/prepare_data.py
   ```
2. **Start training** (run as a module with `-m` so imports like `models.baseline` resolve from the root):
   ```powershell
   .venv\Scripts\python.exe -m training.train --config configs/config.yaml
   ```
