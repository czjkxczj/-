"""全局配置文件"""
import os
import torch

# 路径配置
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
SPLITS_DIR = os.path.join(DATA_DIR, "splits")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")

# 自动检测 TrashNet 数据集位置
_TRASHNET_CANDIDATES = [
    os.path.join(RAW_DIR, "trashnet"),
    os.path.join(ROOT_DIR, "trashnet-master", "trashnet-master", "data", "dataset-resized", "dataset-resized"),
]
TRASHNET_RAW_DIR = None
for _cand in _TRASHNET_CANDIDATES:
    if os.path.isdir(_cand):
        TRASHNET_RAW_DIR = _cand
        break

# 设备配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 数据配置
IMG_SIZE = 224          # 分类模型输入尺寸
DETECT_SIZE = 640       # 检测模型输入尺寸
BATCH_SIZE = 64         # 6GB 显存安全值，可手动调大
NUM_WORKERS = 2

# 类别映射 (统一后的5类)
CLASS_NAMES = ["glass", "paper", "cardboard", "plastic", "metal"]
NUM_CLASSES = len(CLASS_NAMES)

# TrashNet 原始类别到统一类别的映射
TRASHNET_LABEL_MAP = {
    "glass": "glass",
    "paper": "paper",
    "cardboard": "cardboard",
    "plastic": "plastic",
    "metal": "metal",
}

# 训练配置
EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
LR_SCHEDULER = "cosine"     # cosine / step / plateau
EARLY_STOPPING_PATIENCE = 10

# 模型配置
CLASSIFIER_MODELS = ["resnet18", "resnet50", "mobilenet_v2", "shufflenet_v2_x1_0", "efficientnet_b0"]
DETECTOR_MODEL = "yolov8n.pt"  # YOLOv8 nano 预训练权重

# 数据增强配置
AUGMENT_PROB = 0.5
CUTMIX_ALPHA = 1.0
