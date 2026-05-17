"""数据增强 Pipeline —— 阶段 A3"""
import os
import sys
import numpy as np
import cv2
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import AUGMENT_PROB, CUTMIX_ALPHA


def random_horizontal_flip(image, p=AUGMENT_PROB):
    if random.random() < p:
        return cv2.flip(image, 1)
    return image


def random_vertical_flip(image, p=0.3):
    if random.random() < p:
        return cv2.flip(image, 0)
    return image


def random_rotation(image, angle_range=(-30, 30), p=AUGMENT_PROB):
    if random.random() < p:
        h, w = image.shape[:2]
        angle = random.uniform(*angle_range)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        image = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    return image


def random_color_jitter(image, p=AUGMENT_PROB):
    """随机色彩抖动"""
    if random.random() < p:
        brightness = random.uniform(0.7, 1.3)
        contrast = random.uniform(0.7, 1.3)
        saturation = random.uniform(0.7, 1.3)

        img = image.astype(np.float32) / 255.0
        img = img * brightness
        img = (img - 0.5) * contrast + 0.5
        hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = hsv[:, :, 1] * saturation
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return img
    return image


def random_affine(image, p=AUGMENT_PROB):
    """随机仿射变换（模拟透视/变形）"""
    if random.random() < p:
        h, w = image.shape[:2]
        pts1 = np.float32([[0, 0], [w, 0], [0, h]])
        dx = random.uniform(0.05, 0.15) * w
        dy = random.uniform(0.05, 0.15) * h
        pts2 = np.float32([
            [random.uniform(0, dx), random.uniform(0, dy)],
            [random.uniform(w - dx, w), random.uniform(0, dy)],
            [random.uniform(0, dx), random.uniform(h - dy, h)],
        ])
        M = cv2.getAffineTransform(pts1, pts2)
        image = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    return image


def random_erasing(image, p=0.3):
    """随机擦除（模拟遮挡）"""
    if random.random() < p:
        h, w = image.shape[:2]
        area = h * w
        target_area = random.uniform(0.02, 0.2) * area
        aspect_ratio = random.uniform(0.3, 3.3)
        erase_h = int(np.sqrt(target_area * aspect_ratio))
        erase_w = int(np.sqrt(target_area / aspect_ratio))
        if erase_h < h and erase_w < w:
            x = random.randint(0, w - erase_w)
            y = random.randint(0, h - erase_h)
            image[y:y + erase_h, x:x + erase_w] = np.random.randint(0, 256, (erase_h, erase_w, 3), dtype=np.uint8)
    return image


def add_gaussian_noise(image, p=0.3):
    """添加高斯噪声"""
    if random.random() < p:
        sigma = random.uniform(5, 25)
        noise = np.random.normal(0, sigma, image.shape).astype(np.int16)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return image


def cutmix(image1, label1, image2, label2, alpha=CUTMIX_ALPHA):
    """CutMix 混合两张图片"""
    lam = np.random.beta(alpha, alpha)
    h, w = image1.shape[:2]
    cx = np.random.randint(w)
    cy = np.random.randint(h)
    rw = int(w * np.sqrt(1 - lam))
    rh = int(h * np.sqrt(1 - lam))
    x1 = max(cx - rw // 2, 0)
    y1 = max(cy - rh // 2, 0)
    x2 = min(cx + rw // 2, w)
    y2 = min(cy + rh // 2, h)

    mixed = image1.copy()
    mixed[y1:y2, x1:x2] = image2[y1:y2, x1:x2]

    lam_adjusted = 1 - ((x2 - x1) * (y2 - y1)) / (w * h)
    return mixed, label1, label2, lam_adjusted


def apply_augmentations(image, mode="full"):
    """应用增强管道

    Args:
        image: RGB numpy array
        mode: "full" (训练) | "light" (验证时检查增强效果) | "none"
    """
    if mode == "none":
        return image

    if mode == "full":
        image = random_horizontal_flip(image)
        image = random_vertical_flip(image)
        image = random_rotation(image)
        image = random_color_jitter(image)
        image = random_affine(image)
        image = random_erasing(image)
        image = add_gaussian_noise(image)
    elif mode == "light":
        image = random_horizontal_flip(image)
        image = random_color_jitter(image, p=0.3)

    return image


def get_aug_pipeline(image, label=None):
    """完整的增强 pipeline，返回增强后的图像和标签

    用于 collate_fn，支持 CutMix batch 级别的增强
    """
    image = apply_augmentations(image, mode="full")
    return image, label
