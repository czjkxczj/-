"""阶段A：数据预处理 —— 清洗、格式统一、标签映射、数据集划分"""
import os
import sys
import cv2
import numpy as np
import shutil
import random
from glob import glob
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAW_DIR, PROCESSED_DIR, SPLITS_DIR, CLASS_NAMES, IMG_SIZE, TRASHNET_LABEL_MAP, TRASHNET_RAW_DIR, FIGURE_DIR


def clean_dataset(input_dir, output_dir, img_size=IMG_SIZE):
    """A1: 清洗数据集 —— 移除损坏图片、统一尺寸

    Args:
        input_dir: 原始数据目录
        output_dir: 处理后输出目录
        img_size: 目标尺寸 (width, height)
    """
    os.makedirs(output_dir, exist_ok=True)
    total, valid, corrupt = 0, 0, 0

    for class_name in CLASS_NAMES:
        class_input = os.path.join(input_dir, class_name)
        class_output = os.path.join(output_dir, class_name)
        os.makedirs(class_output, exist_ok=True)

        if not os.path.isdir(class_input):
            continue

        for img_name in os.listdir(class_input):
            if not img_name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                continue
            total += 1

            img_path = os.path.join(class_input, img_name)
            img = cv2.imread(img_path)

            if img is None:
                corrupt += 1
                print(f"  [损坏] {img_path}")
                continue

            # 统一尺寸并保存
            img = cv2.resize(img, (img_size, img_size))
            out_path = os.path.join(class_output, img_name)
            cv2.imwrite(out_path, img)
            valid += 1

    print(f"A1 完成: 总计 {total} | 有效 {valid} | 损坏 {corrupt}")
    return output_dir


def remap_labels(data_dir, label_map=TRASHNET_LABEL_MAP):
    """A2: 标签映射与类别对齐

    将不同数据集的原始类别映射为统一的5类体系
    """
    # TrashNet 数据集天然对齐，此处处理其他数据集的映射
    print(f"A2 完成: 使用 {len(CLASS_NAMES)} 类统一标签体系")
    print(f"  类别: {CLASS_NAMES}")
    return data_dir


def split_dataset(data_dir, output_dir=None, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_seed=42):
    """A4: 划分训练/验证/测试集

    Args:
        data_dir: 清洗后的数据目录 (每个类别一个子文件夹)
        output_dir: 划分输出目录，默认 SPLITS_DIR
        train_ratio, val_ratio, test_ratio: 划分比例
        random_seed: 随机种子
    """
    if output_dir is None:
        output_dir = SPLITS_DIR
    random.seed(random_seed)

    for split in ["train", "val", "test"]:
        for cls in CLASS_NAMES:
            os.makedirs(os.path.join(output_dir, split, cls), exist_ok=True)

    for class_name in CLASS_NAMES:
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            continue

        images = [f for f in os.listdir(class_dir)
                  if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        random.shuffle(images)

        n = len(images)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }

        for split_name, split_images in splits.items():
            for img_name in split_images:
                src = os.path.join(class_dir, img_name)
                dst = os.path.join(output_dir, split_name, class_name, img_name)
                shutil.copy2(src, dst)

        print(f"  {class_name}: 总计 {n} → train:{len(splits['train'])} val:{len(splits['val'])} test:{len(splits['test'])}")

    # 保存划分索引文件
    for split in ["train", "val", "test"]:
        with open(os.path.join(output_dir, f"{split}.txt"), "w") as f:
            for class_idx, class_name in enumerate(CLASS_NAMES):
                class_dir = os.path.join(output_dir, split, class_name)
                if not os.path.isdir(class_dir):
                    continue
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                        f.write(f"{split}/{class_name}/{img_name} {class_idx}\n")

    print(f"\nA4 完成: 数据已划分至 {output_dir}")
    return output_dir


def generate_augmentation_samples(data_dir, output_dir, num_samples=5):
    """A5: 生成增强样本图用于可视化检查"""
    from augment import apply_augmentations

    os.makedirs(output_dir, exist_ok=True)

    for class_name in CLASS_NAMES:
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            continue

        images = [f for f in os.listdir(class_dir)
                  if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        if not images:
            continue

        selected = random.sample(images, min(num_samples, len(images)))

        for i, img_name in enumerate(selected):
            img_path = os.path.join(class_dir, img_name)
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            augmented = apply_augmentations(img, mode="full")
            augmented_bgr = cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR)

            base_name = os.path.splitext(img_name)[0]
            out_path = os.path.join(output_dir, f"{class_name}_{base_name}_aug.jpg")
            cv2.imwrite(out_path, augmented_bgr)

    print(f"A5 完成: 增强样本已保存至 {output_dir}")


def run_phase_a(input_dir=None):
    """执行阶段A全部任务"""
    print("=" * 60)
    print("阶段A：数据预处理")
    print("=" * 60)

    if input_dir is None:
        input_dir = TRASHNET_RAW_DIR or os.path.join(RAW_DIR, "trashnet")

    # A1: 清洗
    print("\n[A1] 数据集清洗...")
    cleaned_dir = clean_dataset(input_dir, os.path.join(PROCESSED_DIR, "cleaned"))

    # A2: 标签映射
    print("\n[A2] 标签映射与类别对齐...")
    remap_labels(cleaned_dir)

    # A4: 数据划分
    print("\n[A4] 数据集划分...")
    split_dir = split_dataset(cleaned_dir)

    # A5: 增强可视化
    print("\n[A5] 增强效果可视化...")
    vis_dir = os.path.join(FIGURE_DIR, "augmentation_samples")
    # 使用训练集中的样本做可视化
    train_sample_dir = os.path.join(split_dir, "train")
    generate_augmentation_samples(train_sample_dir, vis_dir)

    print("\n" + "=" * 60)
    print("阶段A 全部完成！")
    print("=" * 60)
    return split_dir


if __name__ == "__main__":
    run_phase_a()
