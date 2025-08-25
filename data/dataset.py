from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader


NIH_CLASSES: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]


@dataclass
class NIHPaths:
    images_root: str
    data_entry_csv: str
    train_val_list: Optional[str] = None
    test_list: Optional[str] = None


def build_image_index_cache(images_root: str, cache_file: str) -> Dict[str, str]:
    images_root_path = Path(images_root)
    print(f"[Index] Scanning images under {images_root_path} ... This runs once and will be cached")
    mapping: Dict[str, str] = {}
    # Expect structure images_XXX/images/*.png
    for sub in sorted(images_root_path.glob("images_*")):
        images_dir = sub / "images"
        if not images_dir.exists():
            continue
        for p in images_dir.glob("*.png"):
            mapping[p.name] = str(p)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(mapping, f)
    print(f"[Index] Cached {len(mapping)} images to {cache_file}")
    return mapping


def load_image_index(images_root: str) -> Dict[str, str]:
    cache_path = Path(images_root) / "image_index_to_path.json"
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return build_image_index_cache(images_root, str(cache_path))


class ChestXray14Dataset(Dataset):
    def __init__(
        self,
        images_root: str,
        data_entry_csv: str,
        image_names: List[str],
        transform=None,
        class_names: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        self.images_root = images_root
        self.transform = transform
        self.class_names = class_names or NIH_CLASSES

        df = pd.read_csv(data_entry_csv)
        # Build mapping from image name to multi-hot labels
        self.name_to_target = {}
        for _, row in df.iterrows():
            name: str = row["Image Index"]
            labels_str: str = row["Finding Labels"]
            labels = [l.strip() for l in labels_str.split("|")]
            target = np.zeros(len(self.class_names), dtype=np.float32)
            for i, cls in enumerate(self.class_names):
                if cls in labels:
                    target[i] = 1.0
            self.name_to_target[name] = target

        # Load image path index
        self.index_map = load_image_index(images_root)

        # Filter to existing names and with labels
        names_filtered: List[str] = []
        for n in image_names:
            if n in self.name_to_target and n in self.index_map:
                names_filtered.append(n)
        self.image_names = names_filtered

        # Precompute pos counts for potential pos_weight
        self.pos_counts = np.zeros(len(self.class_names), dtype=np.int64)
        for n in self.image_names:
            self.pos_counts += self.name_to_target[n].astype(np.int64)

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        name = self.image_names[idx]
        path = self.index_map[name]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        target = torch.from_numpy(self.name_to_target[name])
        return img, target, name


def split_from_lists(paths: NIHPaths, val_ratio: float = 0.1, seed: int = 42) -> Tuple[List[str], List[str], List[str]]:
    # Determine splits from provided lists; if no val list given, split train_val into train/val
    if paths.train_val_list is None:
        raise ValueError("train_val_list must be provided for splitting")
    with open(paths.train_val_list, "r", encoding="utf-8") as f:
        trainval = [line.strip() for line in f if line.strip()]
    if paths.test_list and os.path.exists(paths.test_list):
        with open(paths.test_list, "r", encoding="utf-8") as f:
            test_list = [line.strip() for line in f if line.strip()]
    else:
        test_list = []

    train_list, val_list = train_test_split(trainval, test_size=val_ratio, random_state=seed)
    return train_list, val_list, test_list


def build_dataloaders(
    paths: NIHPaths,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 0,
    val_ratio: float = 0.1,
    seed: int = 42,
):
    import torchvision.transforms as T

    train_list, val_list, test_list = split_from_lists(paths, val_ratio=val_ratio, seed=seed)

    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    train_tfms = T.Compose(
        [
            T.Resize((image_size, image_size)),
            # Conservative augmentations for medical imaging
            T.RandomRotation(degrees=7),
            T.ToTensor(),
            normalize,
        ]
    )
    eval_tfms = T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            normalize,
        ]
    )

    train_ds = ChestXray14Dataset(
        images_root=paths.images_root,
        data_entry_csv=paths.data_entry_csv,
        image_names=train_list,
        transform=train_tfms,
    )
    val_ds = ChestXray14Dataset(
        images_root=paths.images_root,
        data_entry_csv=paths.data_entry_csv,
        image_names=val_list,
        transform=eval_tfms,
    )
    test_ds = (
        ChestXray14Dataset(
            images_root=paths.images_root,
            data_entry_csv=paths.data_entry_csv,
            image_names=test_list,
            transform=eval_tfms,
        )
        if test_list
        else None
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = (
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        if test_ds is not None
        else None
    )

    return train_loader, val_loader, test_loader, train_ds 