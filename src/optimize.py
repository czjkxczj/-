"""阶段C：模型优化 —— 增广策略、学习率调度、轻量化对比、类别不平衡处理"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    DEVICE, NUM_CLASSES, IMG_SIZE, BATCH_SIZE, NUM_WORKERS,
    MODEL_DIR, LOG_DIR, FIGURE_DIR, CLASS_NAMES,
)
from dataset import create_dataloaders, get_transforms
from train_classifier import build_classifier, load_classifier_weights, train_one_epoch, validate, evaluate_model
from utils import AverageMeter, accuracy, compute_metrics, format_time, log_experiment


def train_with_scheduler(model_name, data_dir, scheduler_type="cosine", epochs=50):
    """C2: 测试不同学习率调度策略"""
    print(f"\n--- C2: 学习率调度对比 ({scheduler_type}) ---")

    loaders = create_dataloaders(data_dir, batch_size=BATCH_SIZE)
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    model = build_classifier(model_name)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    if scheduler_type == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    elif scheduler_type == "step":
        scheduler = StepLR(optimizer, step_size=15, gamma=0.1)
    elif scheduler_type == "plateau":
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    patience_counter = 0
    lr_history = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, epoch)

        if scheduler_type == "plateau":
            val_loss, val_acc, metrics = validate(model, val_loader, criterion, epoch)
            scheduler.step(val_loss)
        else:
            val_loss, val_acc, metrics = validate(model, val_loader, criterion, epoch)
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        lr_history.append(current_lr)

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(),
                       os.path.join(MODEL_DIR, f"{model_name}_{scheduler_type}_best.pth"))
        else:
            patience_counter += 1

        if patience_counter >= 10:
            print(f"  早停触发于 epoch {epoch}")
            break

    return best_acc, lr_history


def compare_models(data_dir):
    """C3: 模型轻量化对比"""
    print("\n" + "=" * 60)
    print("C3: 模型轻量化对比")
    print("=" * 60)

    models_config = ["resnet18", "mobilenet_v2", "shufflenet_v2_x1_0", "efficientnet_b0"]

    results = []
    for model_name in models_config:
        try:
            model = build_classifier(model_name)
            n_params = sum(p.numel() for p in model.parameters())
            n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

            # 估算 FLOPs (简化计算)
            from torchvision.models import resnet18
            dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)

            # 测推理速度
            model.eval()
            with torch.no_grad():
                # Warm-up
                for _ in range(10):
                    _ = model(dummy_input)
                # 计时
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                start = time.time()
                for _ in range(100):
                    _ = model(dummy_input)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.time() - start

            fps = 100 / elapsed
            model_size_mb = os.path.getsize if False else 0  # Placeholder

            result = {
                "model": model_name,
                "params (M)": round(n_params / 1e6, 2),
                "trainable (M)": round(n_trainable / 1e6, 2),
                "FPS (GPU)": round(fps, 1),
            }
            results.append(result)
            print(f"  {model_name}: {n_params/1e6:.2f}M 参数 | GPU FPS: {fps:.1f}")

        except Exception as e:
            print(f"  {model_name}: 错误 - {e}")

    # 打印对比表
    print("\n  模型对比汇总:")
    print(f"  {'模型':<25} {'参数量':<12} {'GPU FPS':<10}")
    print(f"  {'-'*47}")
    for r in results:
        print(f"  {r['model']:<25} {r['params (M)']:<12} {r['FPS (GPU)']:<10}")

    return results


def train_with_class_weights(model_name, data_dir, use_weights=True, epochs=50):
    """C4: 类别不平衡处理 —— 加权损失"""
    print(f"\n--- C4: 类别不平衡处理 (加权loss={'是' if use_weights else '否'}) ---")

    loaders = create_dataloaders(data_dir, batch_size=BATCH_SIZE)
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # 计算类别权重 (基于训练集分布)
    if use_weights:
        class_counts = np.zeros(NUM_CLASSES)
        for _, labels in train_loader:
            for lbl in labels.numpy():
                class_counts[lbl] += 1
        class_counts = np.maximum(class_counts, 1)
        class_weights = 1.0 / class_counts
        class_weights = class_weights / class_weights.sum() * NUM_CLASSES
        class_weights = torch.FloatTensor(class_weights).to(DEVICE)
        print(f"  类别权重: {class_weights.cpu().numpy()}")
    else:
        class_weights = None

    model = build_classifier(model_name)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, epoch)
        val_loss, val_acc, metrics = validate(model, val_loader, criterion, epoch)
        scheduler.step()

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= 10:
            break

    return best_acc


def export_model(model_name, checkpoint_path, output_dir=None):
    """C5: 导出最优模型为 .pth 和 .onnx"""
    if output_dir is None:
        output_dir = MODEL_DIR

    model = build_classifier(model_name, dropout=0.0)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    # 兼容不同保存格式
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    load_classifier_weights(model, state_dict, strict=False)

    model.eval()

    # 保存 .pth
    pth_path = os.path.join(output_dir, f"{model_name}_final.pth")
    torch.save(model.state_dict(), pth_path)
    print(f"已保存 PyTorch 模型: {pth_path}")

    # 导出 ONNX
    onnx_path = os.path.join(output_dir, f"{model_name}_final.onnx")
    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
    torch.onnx.export(
        model, dummy_input, onnx_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=12,
    )
    print(f"已导出 ONNX 模型: {onnx_path}")

    return pth_path, onnx_path


def run_phase_c(data_dir=None):
    """执行阶段C全部任务"""
    print("=" * 60)
    print("阶段C：模型优化")
    print("=" * 60)

    if data_dir is None:
        from config import SPLITS_DIR
        data_dir = SPLITS_DIR

    # C2: 学习率调度对比
    print("\n[C2] 学习率调度策略对比")
    for sched in ["cosine", "step"]:
        acc, lr_hist = train_with_scheduler("mobilenet_v2", data_dir, scheduler_type=sched, epochs=30)
        print(f"  {sched}: Best Acc = {acc:.2f}%")

    # C3: 模型轻量化对比
    print("\n[C3] 模型轻量化对比")
    compare_models(data_dir)

    # C4: 类别不平衡处理
    print("\n[C4] 类别不平衡处理")
    acc_weighted = train_with_class_weights("mobilenet_v2", data_dir, use_weights=True, epochs=30)
    acc_unweighted = train_with_class_weights("mobilenet_v2", data_dir, use_weights=False, epochs=30)
    print(f"  加权 Loss: {acc_weighted:.2f}% | 无加权: {acc_unweighted:.2f}%")

    print("\n" + "=" * 60)
    print("阶段C 完成！")
    print("=" * 60)


if __name__ == "__main__":
    run_phase_c()
