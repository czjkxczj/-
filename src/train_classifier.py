"""阶段B：分类模型训练脚本 —— Baseline 训练 + 指标记录"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from torchvision import models

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    DEVICE, NUM_CLASSES, IMG_SIZE, BATCH_SIZE, NUM_WORKERS,
    EPOCHS, LEARNING_RATE, WEIGHT_DECAY, MODEL_DIR, LOG_DIR, CLASS_NAMES,
)
from dataset import create_dataloaders
from utils import AverageMeter, accuracy, compute_metrics, format_time, log_experiment


def _make_classifier(in_features, num_classes, dropout):
    """统一构造分类头，无论 dropout 是否为 0 都保持相同结构 (Sequential)

    这样 state_dict 的 key 永远形如 fc.1.weight / classifier.1.1.weight，
    避免训练(含 dropout)和推理(无 dropout)时 key 不一致导致权重加载失败。
    nn.Dropout(0) 在 eval 模式下等价于恒等映射。
    """
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )


def build_classifier(model_name="resnet18", num_classes=NUM_CLASSES, pretrained=True, dropout=0.0):
    """构建分类模型

    Args:
        model_name: resnet18 | resnet50 | mobilenet_v2 | shufflenet_v2_x1_0
        num_classes: 输出类别数
        pretrained: 是否加载预训练权重
        dropout: 分类头 dropout 比例（>0 可提升泛化）
    """
    if model_name == "resnet18":
        model = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        model.fc = _make_classifier(model.fc.in_features, num_classes, dropout)
    elif model_name == "resnet50":
        model = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        model.fc = _make_classifier(model.fc.in_features, num_classes, dropout)
    elif model_name == "mobilenet_v2":
        model = models.mobilenet_v2(weights="IMAGENET1K_V2" if pretrained else None)
        model.classifier[1] = _make_classifier(model.classifier[1].in_features, num_classes, dropout)
    elif model_name == "shufflenet_v2_x1_0":
        model = models.shufflenet_v2_x1_0(weights="IMAGENET1K_V1" if pretrained else None)
        model.fc = _make_classifier(model.fc.in_features, num_classes, dropout)
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        model.classifier[1] = _make_classifier(model.classifier[1].in_features, num_classes, dropout)
    else:
        raise ValueError(f"不支持的模型: {model_name}")

    return model.to(DEVICE)


def load_classifier_weights(model, state_dict, strict=True):
    """加载权重，兼容旧版 checkpoint（分类头没有 Sequential 包裹的情况）

    旧版 mobilenet_v2 checkpoint 的 key 为 classifier.1.weight，
    新版统一为 classifier.1.1.weight（始终经过 Sequential 包裹）。
    此函数自动检测并做 key 映射。
    """
    model_sd = model.state_dict()
    # 检查是否有 key 需要映射
    need_remap = False
    for k in state_dict:
        if k not in model_sd:
            need_remap = True
            break
    if not need_remap:
        model.load_state_dict(state_dict, strict=strict)
        return model

    # 尝试映射 key：扁平 key → 带 .1. 的 key
    remapped = {}
    for k, v in state_dict.items():
        if k in model_sd:
            remapped[k] = v
        else:
            # 尝试插入 .1 或 .0 位置
            parts = k.split('.')
            found = False
            # 试各种可能的映射
            candidates = []
            # classifier.1.weight → classifier.1.1.weight
            if len(parts) >= 3 and parts[-2].isdigit():
                candidates.append('.'.join(parts[:-1] + ['1', parts[-1]]))
                candidates.append('.'.join(parts[:-1] + ['0', parts[-1]]))
            # classifier.1.1.weight → classifier.1.weight
            if len(parts) >= 4 and parts[-2] in ('0', '1'):
                candidates.append('.'.join(parts[:-2] + [parts[-1]]))
            for c in candidates:
                if c in model_sd:
                    remapped[c] = v
                    found = True
                    break
            if not found:
                remapped[k] = v  # keep original, will be skipped by strict=False

    model.load_state_dict(remapped, strict=False)
    return model


def freeze_backbone(model, model_name, freeze=True):
    """冻结骨干网络，只训练分类头（提升小数据泛化）

    使用场景：TrashNet 只有 ~2500 张，冻结预训练 backbone 可防止过拟合
    """
    if not freeze:
        return
    # 不同模型的分类头命名不同
    head_params = []
    for name, param in model.named_parameters():
        if "fc" in name or "classifier" in name:
            head_params.append(name)
            param.requires_grad = True
        else:
            param.requires_grad = False
    print(f"  骨干网络已冻结，仅训练分类头参数: {len(head_params)} 组")


def train_one_epoch(model, dataloader, criterion, optimizer, epoch, writer=None):
    """训练一个 epoch"""
    model.train()
    losses = AverageMeter()
    top1 = AverageMeter()
    batch_time = AverageMeter()

    start = time.time()
    for i, (images, targets) in enumerate(dataloader):
        images = images.to(DEVICE)
        targets = targets.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        prec1 = accuracy(outputs, targets, topk=(1,))[0]
        losses.update(loss.item(), images.size(0))
        top1.update(prec1.item(), images.size(0))
        batch_time.update(time.time() - start)
        start = time.time()

        if i % 50 == 0:
            print(f"  Epoch [{epoch}] Batch [{i}/{len(dataloader)}] "
                  f"Loss: {losses.val:.4f} ({losses.avg:.4f}) "
                  f"Acc@1: {top1.val:.2f}% ({top1.avg:.2f}%)")

    if writer:
        writer.add_scalar("train/loss", losses.avg, epoch)
        writer.add_scalar("train/acc", top1.avg, epoch)

    return losses.avg, top1.avg


def validate(model, dataloader, criterion, epoch, writer=None):
    """验证"""
    model.eval()
    losses = AverageMeter()
    top1 = AverageMeter()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(DEVICE)
            targets = targets.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, targets)

            prec1 = accuracy(outputs, targets, topk=(1,))[0]
            losses.update(loss.item(), images.size(0))
            top1.update(prec1.item(), images.size(0))

            _, preds = outputs.topk(1, 1, True, True)
            all_preds.extend(preds.cpu().numpy().flatten())
            all_targets.extend(targets.cpu().numpy())

    metrics = compute_metrics(all_targets, all_preds)

    if writer:
        writer.add_scalar("val/loss", losses.avg, epoch)
        writer.add_scalar("val/acc", top1.avg, epoch)

    print(f"  Val Epoch [{epoch}] Loss: {losses.avg:.4f} Acc: {top1.avg:.2f}% "
          f"Precision: {metrics['precision']:.4f} Recall: {metrics['recall']:.4f} F1: {metrics['f1']:.4f}")

    return losses.avg, top1.avg, metrics


def train_model(model_name, data_dir, epochs=EPOCHS, lr=LEARNING_RATE, batch_size=BATCH_SIZE):
    """完整的模型训练流程"""
    print(f"\n{'=' * 60}")
    print(f"训练模型: {model_name}")
    print(f"设备: {DEVICE}")
    print(f"{'=' * 60}")

    # 数据加载
    loaders = create_dataloaders(data_dir, batch_size=batch_size)
    if "train" not in loaders or "val" not in loaders:
        raise FileNotFoundError(f"数据目录 {data_dir} 中缺少 train/val 子目录")

    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # 模型、损失函数、优化器
    model = build_classifier(model_name)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    # TensorBoard
    writer = SummaryWriter(os.path.join(LOG_DIR, f"{model_name}_{int(time.time())}"))

    best_acc = 0.0
    best_model_path = os.path.join(MODEL_DIR, f"{model_name}_best.pth")
    patience_counter = 0

    print(f"\n开始训练 - {epochs} epochs")
    train_start = time.time()

    for epoch in range(1, epochs + 1):
        print(f"\n--- Epoch {epoch}/{epochs} ---")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, epoch, writer)
        val_loss, val_acc, metrics = validate(model, val_loader, criterion, epoch, writer)

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"  LR: {current_lr:.6f}")

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_acc": best_acc,
                "metrics": metrics,
            }, best_model_path)
            print(f"  [*] 新最佳模型已保存 (Acc: {best_acc:.2f}%)")
        else:
            patience_counter += 1

        if patience_counter >= 10:
            print(f"\n早停触发: 连续 {10} 个 epoch 无提升")
            break

    train_time = format_time(time.time() - train_start)
    print(f"\n训练完成! 耗时: {train_time} | 最佳准确率: {best_acc:.2f}%")

    writer.close()

    # 记录实验
    exp_config = {"model": model_name, "epochs": epoch, "lr": lr, "batch_size": batch_size}
    log_experiment(LOG_DIR, f"classifier_{model_name}", exp_config,
                   {"best_acc": best_acc, "train_time": train_time})

    return model, best_acc


def evaluate_model(model, test_loader):
    """在测试集上评估模型"""
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(DEVICE)
            targets = targets.to(DEVICE)
            outputs = model(images)
            _, preds = outputs.topk(1, 1, True, True)
            all_preds.extend(preds.cpu().numpy().flatten())
            all_targets.extend(targets.cpu().numpy())

    metrics = compute_metrics(all_targets, all_preds)

    print("\n" + "=" * 60)
    print("测试集评估结果")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # 每类准确率
    from sklearn.metrics import classification_report
    print("\n分类报告:")
    print(classification_report(all_targets, all_preds, target_names=CLASS_NAMES, zero_division=0))

    return metrics


def run_phase_b(data_dir=None, epochs=None, model=None):
    """执行阶段B全部任务

    Args:
        model: 指定单个模型名称，如 "mobilenet_v2"。不传则训练全部5个。
    """
    print("=" * 60)
    print("阶段B：模型训练 - 基线")
    print("=" * 60)

    if data_dir is None:
        from config import SPLITS_DIR
        data_dir = SPLITS_DIR
    if epochs is None:
        from config import EPOCHS
        epochs = EPOCHS

    results = {}
    from config import CLASSIFIER_MODELS
    models_to_train = [model] if model else CLASSIFIER_MODELS

    for model_name in models_to_train:
        _, best_acc = train_model(model_name, data_dir, epochs=epochs)
        results[model_name] = best_acc

    print("\n" + "=" * 60)
    print("阶段B 基线训练结果汇总")
    print("=" * 60)
    for name, acc in results.items():
        print(f"  {name}: {acc:.2f}%")

    return results


if __name__ == "__main__":
    run_phase_b()
