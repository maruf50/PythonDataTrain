import os
from typing import List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

DEFAULT_TARGET_COLUMNS = ["DR", "ARMD", "ODC"]


class RetinalDataset(Dataset):
    """Simple multi-label retinal fundus dataset."""

    def __init__(
        self,
        csv_file_or_df: Union[str, pd.DataFrame],
        img_dir: str,
        target_columns: Optional[List[str]] = None,
        id_column: str = "ID",
        image_extension: str = ".png",
    ):
        if isinstance(csv_file_or_df, str):
            self.df = pd.read_csv(csv_file_or_df)
        else:
            self.df = csv_file_or_df.copy()

        self.img_dir = img_dir
        self.id_column = id_column
        self.image_extension = image_extension
        self.target_columns = target_columns or DEFAULT_TARGET_COLUMNS

        for col in self.target_columns:
            if col not in self.df.columns:
                self.df[col] = -1.0
            else:
                self.df[col] = self.df[col].fillna(-1.0).astype(float)

        self.labels = self.df[self.target_columns].values.astype(np.float32)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _resolve_image_path(self, img_id: Union[int, str]) -> str:
        name = str(int(img_id)) if isinstance(img_id, float) and img_id.is_integer() else str(img_id)
        if not os.path.splitext(name)[1]:
            for ext in [self.image_extension, ".jpg", ".jpeg", ".png"]:
                candidate = os.path.join(self.img_dir, f"{name}{ext}")
                if os.path.exists(candidate):
                    return candidate
            return os.path.join(self.img_dir, f"{name}{self.image_extension}")
        return os.path.join(self.img_dir, name)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_id = self.df.iloc[idx][self.id_column]
        img_path = self._resolve_image_path(img_id)

        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")

        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        targets = torch.tensor(self.labels[idx], dtype=torch.float32)
        return image, targets
