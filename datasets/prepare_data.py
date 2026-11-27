import os
import pandas as pd

RAW_CSV = "data/raw/train.csv"
IMAGE_DIR = "data/raw"
OUT_CSV = "data/processed/train_clean.csv"

ID_COL = "ID"
TARGET_COLS = ["DR", "ARMD", "ODC"]
VALID_EXTS = [".png", ".jpg", ".jpeg"]

# 1. Load only the needed columns (removes unnecessary disease columns)
df = pd.read_csv(RAW_CSV, usecols=[ID_COL] + TARGET_COLS)

# 2. Remove rows with null or duplicate IDs
df = df.dropna(subset=[ID_COL]).drop_duplicates(subset=[ID_COL]).copy()

# 3. Remove rows where ALL target labels are null
df = df.dropna(subset=TARGET_COLS, how="all").copy()

# 4. Fill remaining partial nulls with -1 (masked unknown) and keep only valid {0, 1, -1}
for col in TARGET_COLS:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1)
    df = df[df[col].isin([0, 1, -1])]

# 5. Keep only rows whose image file actually exists in data/raw/
def image_exists(img_id):
    name = str(int(img_id)) if isinstance(img_id, float) and img_id.is_integer() else str(img_id)
    if os.path.splitext(name)[1]:
        return os.path.exists(os.path.join(IMAGE_DIR, name))
    return any(os.path.exists(os.path.join(IMAGE_DIR, f"{name}{ext}")) for ext in VALID_EXTS)

df = df[df[ID_COL].apply(image_exists)].reset_index(drop=True)

# 6. Save cleaned dataset
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
df.to_csv(OUT_CSV, index=False)
print(f"Saved {len(df)} clean rows to {OUT_CSV}")