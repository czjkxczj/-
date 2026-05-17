"""阶段B：YOLOv8 目标检测训练脚本"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DETECT_SIZE, MODEL_DIR, LOG_DIR


def create_yolo_dataset(data_dir, output_yaml="waste_detect.yaml"):
    """创建 YOLO 格式的数据集配置文件"""
    import yaml

    # YOLO 需要特定格式的数据集
    # 如果数据已标记检测框，使用此函数生成配置
    yaml_content = {
        "path": data_dir,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 5,
        "names": ["glass", "paper", "cardboard", "plastic", "metal"],
    }

    yaml_path = os.path.join(data_dir, output_yaml)
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_content, f)
    print(f"YOLO 配置文件已保存: {yaml_path}")
    return yaml_path


def train_yolo(data_yaml, model_name="yolov8n.pt", epochs=50, imgsz=DETECT_SIZE):
    """训练 YOLOv8 目标检测模型"""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("请先安装 ultralytics: pip install ultralytics")
        return None

    model = YOLO(model_name)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=16,
        device=0,
        project=os.path.join(LOG_DIR, "yolo"),
        name=f"train_{os.path.basename(model_name).replace('.pt', '')}",
        patience=20,
        save=True,
        save_period=10,
        val=True,
    )

    # 导出最佳模型
    best_pt = os.path.join(LOG_DIR, "yolo", f"train_{os.path.basename(model_name).replace('.pt', '')}", "weights", "best.pt")
    model.export(format="onnx")

    print(f"YOLO 训练完成，最佳模型: {best_pt}")
    return results


def validate_yolo(model_path, data_yaml):
    """验证 YOLO 模型"""
    from ultralytics import YOLO

    model = YOLO(model_path)
    metrics = model.val(data=data_yaml)
    print(f"YOLO 验证结果: mAP50={metrics.box.map50:.4f}, mAP50-95={metrics.box.map:.4f}")
    return metrics


def run_phase_b_yolo(data_dir=None):
    """执行阶段B - YOLO 部分"""
    print("=" * 60)
    print("阶段B：YOLOv8 目标检测训练")
    print("=" * 60)

    if data_dir is None:
        from config import PROCESSED_DIR
        data_dir = os.path.join(PROCESSED_DIR, "cleaned")

    yaml_path = create_yolo_dataset(data_dir)
    results = train_yolo(yaml_path)
    return results


if __name__ == "__main__":
    run_phase_b_yolo()
