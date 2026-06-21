"""数据集类：加载 TrashNet 等数据集，封装为 PyTorch Dataset"""
import os
import sys
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CLASS_NAMES, IMG_SIZE


class TrashNetDataset(Dataset):
    """TrashNet 数据集加载器

    期望目录结构：
        raw/trashnet/
            glass/
            paper/
            cardboard/
            plastic/
            metal/
            trash/
    """

    def __init__(self, root_dir, split="train", transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.labels = []

        for label_idx, class_name in enumerate(CLASS_NAMES):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    self.samples.append(os.path.join(class_dir, img_name))
                    self.labels.append(label_idx)

        print(f"加载 {split} 数据集: {len(self.samples)} 张图片, {len(CLASS_NAMES)} 类")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]

        img = cv2.imread(img_path)
        if img is None:
            # 损坏图片返回黑色图
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            img = self.transform(img)

        return img, label


class ImageFolderDataset(Dataset):
    """通用图片文件夹数据集，支持 train/val/test 划分文件"""

    def __init__(self, root_dir, file_list=None, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.labels = []

        if file_list and os.path.exists(file_list):
            with open(file_list, "r") as f:
                for line in f:
                    path, label = line.strip().split()
                    self.samples.append(os.path.join(root_dir, path))
                    self.labels.append(int(label))
        else:
            for label_idx, class_name in enumerate(CLASS_NAMES):
                class_dir = os.path.join(root_dir, class_name)
                if not os.path.isdir(class_dir):
                    continue
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                        self.samples.append(os.path.join(class_dir, img_name))
                        self.labels.append(label_idx)

        print(f"加载数据集: {len(self.samples)} 张图片")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]

        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            img = self.transform(img)

        return img, label


def get_transforms(mode="train", img_size=IMG_SIZE):
    """获取数据变换管道（增强版 —— 提升泛化能力）

    Args:
        mode: "train" | "val" | "test"
        img_size: 目标图片尺寸
    """
    # 共用标准化
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    if mode == "train":
        # ★ 更强的训练增强：RandAugment + 更丰富的几何/颜色变换
        try:
            from torchvision.transforms import v2
            # torchvision >= 0.15 可用 v2 版本
            return v2.Compose([
                v2.ToImage(),
                v2.RandomResizedCrop(img_size, scale=(0.7, 1.0), antialias=True),
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomVerticalFlip(p=0.2),
                v2.RandAugment(num_ops=2, magnitude=9),
                v2.ToDtype(torch.float32, scale=True),
                normalize,
            ])
        except (ImportError, AttributeError):
            pass

        # 退而求其次：标准 torchvision 增强（加强版）
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            normalize,
        ])


def create_dataloaders(data_dir, batch_size=32, num_workers=2):
    """创建训练/验证/测试 DataLoader"""
    train_transform = get_transforms("train")
    val_transform = get_transforms("val")

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")

    import torch
    pin = torch.cuda.is_available()

    loaders = {}
    if os.path.isdir(train_dir):
        train_ds = ImageFolderDataset(train_dir, transform=train_transform)
        loaders["train"] = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                       num_workers=num_workers, pin_memory=pin)
    if os.path.isdir(val_dir):
        val_ds = ImageFolderDataset(val_dir, transform=val_transform)
        loaders["val"] = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                     num_workers=num_workers, pin_memory=pin)
    if os.path.isdir(test_dir):
        test_ds = ImageFolderDataset(test_dir, transform=val_transform)
        loaders["test"] = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                                      num_workers=num_workers, pin_memory=pin)

    return loaders
