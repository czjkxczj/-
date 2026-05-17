"""垃圾分类识别 GUI —— 环境检测 + 数据预处理 + 图片识别 + 模型训练 + 模型优化 + 目标检测"""
import sys
import os
import time
import threading
import queue

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import gradio as gr
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from config import CLASS_NAMES, CLASSIFIER_MODELS, SPLITS_DIR, EPOCHS, DEVICE, WEIGHT_DECAY
from config import RAW_DIR, PROCESSED_DIR, MODEL_DIR, LOG_DIR, FIGURE_DIR, IMG_SIZE, NUM_CLASSES
from inference import WasteClassifier
from dataset import create_dataloaders
from train_classifier import build_classifier, train_one_epoch, validate, evaluate_model
from utils import AverageMeter, accuracy, compute_metrics, format_time

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "outputs", "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def get_trained_models():
    models = []
    if not os.path.isdir(MODEL_DIR):
        return models
    for f in sorted(os.listdir(MODEL_DIR)):
        if f.endswith(("_best.pth", "_final.pth")):
            name = f.replace("_best.pth", "").replace("_final.pth", "")
            path = os.path.join(MODEL_DIR, f)
            size_mb = os.path.getsize(path) / (1024 * 1024)
            models.append((f"{name} ({size_mb:.1f}MB)", path))
    return models


# ══════════════════════════════════════════
#  Tab 1: 环境检测
# ══════════════════════════════════════════
def build_env_tab():
    with gr.Column():
        gr.Markdown("## 运行环境检测")

        with gr.Row():
            check_btn = gr.Button("开始检测", variant="primary", size="lg")
            refresh_gpu_btn = gr.Button("刷新 GPU 信息")

        env_output = gr.Markdown("点击「开始检测」查看环境信息...")

    def check_env():
        lines = []
        lines.append("### 基础环境")
        lines.append(f"- **Python**: {sys.version}")
        lines.append(f"- **PyTorch**: {torch.__version__}")

        try:
            import ultralytics
            lines.append(f"- **Ultralytics**: {ultralytics.__version__}")
        except Exception:
            lines.append("- **Ultralytics**: 未安装")

        try:
            import cv2
            lines.append(f"- **OpenCV**: {cv2.__version__}")
        except Exception:
            lines.append("- **OpenCV**: 未安装")

        try:
            import gradio as _gr
            lines.append(f"- **Gradio**: {_gr.__version__}")
        except Exception:
            lines.append("- **Gradio**: 未安装")

        lines.append("")
        lines.append("### 加速设备")
        lines.append(f"- **设备**: {DEVICE}")
        lines.append(f"- **CUDA 可用**: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            lines.append(f"- **CUDA 版本**: {torch.version.cuda}")
            lines.append(f"- **cuDNN 版本**: {torch.backends.cudnn.version()}")
            lines.append(f"- **GPU 数量**: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                mem_gb = props.total_memory / (1024**3)
                lines.append(f"- **GPU {i}**: {props.name} ({mem_gb:.1f} GB)")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            lines.append("- **MPS (Apple Silicon)**: 可用")

        lines.append("")
        lines.append("### 项目路径")
        lines.append(f"- **项目根目录**: {ROOT}")
        lines.append(f"- **原始数据**: {RAW_DIR}")
        lines.append(f"- **处理后数据**: {PROCESSED_DIR}")
        lines.append(f"- **数据集划分**: {SPLITS_DIR}")
        lines.append(f"- **模型保存**: {MODEL_DIR}")
        lines.append(f"- **日志目录**: {LOG_DIR}")
        lines.append(f"- **图表目录**: {FIGURE_DIR}")

        return "\n".join(lines)

    check_btn.click(fn=check_env, outputs=[env_output])
    refresh_gpu_btn.click(fn=lambda: "重新点击「开始检测」刷新完整信息", outputs=[env_output])


# ══════════════════════════════════════════
#  Tab 2: 数据预处理
# ══════════════════════════════════════════
def build_preprocess_tab():
    from data_preprocessing import clean_dataset, split_dataset, generate_augmentation_samples

    with gr.Column():
        gr.Markdown("## 数据预处理")

        with gr.Row():
            input_dir = gr.Textbox(label="原始数据目录", value=os.path.join(RAW_DIR, "trashnet"))
            img_size_sl = gr.Slider(minimum=64, maximum=512, value=IMG_SIZE, step=32, label="统一尺寸")

        with gr.Row():
            train_ratio_sl = gr.Slider(minimum=0.5, maximum=0.9, value=0.7, step=0.05, label="训练集比例")
            val_ratio_sl = gr.Slider(minimum=0.05, maximum=0.3, value=0.15, step=0.05, label="验证集比例")

        with gr.Row():
            clean_btn = gr.Button("A1: 清洗数据集", variant="secondary")
            split_btn = gr.Button("A4: 划分数据集", variant="secondary")
            aug_btn = gr.Button("A5: 生成增强样本", variant="secondary")
            full_preprocess_btn = gr.Button("一键预处理全部", variant="primary")

        preprocess_log = gr.Textbox(label="预处理日志", lines=18, max_lines=30, autoscroll=True)

    def run_clean(data_dir, size):
        try:
            cleaned = os.path.join(PROCESSED_DIR, "cleaned")
            clean_dataset(data_dir, cleaned, img_size=int(size))
            return f"清洗完成 → {cleaned}\n请用该目录进行「划分数据集」"
        except Exception as e:
            return f"清洗失败: {e}"

    def run_split(data_dir, train_r, val_r):
        try:
            cleaned = os.path.join(PROCESSED_DIR, "cleaned")
            if not os.path.isdir(cleaned):
                return "请先执行「A1 清洗数据集」，确保清洗后的数据存在"
            test_r = round(1.0 - train_r - val_r, 2)
            if test_r <= 0:
                return f"训练+验证比例超过 1.0 (当前 {train_r + val_r})，请调整"
            split_dataset(cleaned, SPLITS_DIR, train_ratio=train_r, val_ratio=val_r, test_ratio=test_r)
            return f"划分完成 → {SPLITS_DIR}"
        except Exception as e:
            return f"划分失败: {e}"

    def run_aug():
        try:
            train_sample = os.path.join(SPLITS_DIR, "train")
            if not os.path.isdir(train_sample):
                return "请先执行「A4 划分数据集」"
            vis_dir = os.path.join(FIGURE_DIR, "augmentation_samples")
            generate_augmentation_samples(train_sample, vis_dir)
            return f"增强样本已保存 → {vis_dir}"
        except Exception as e:
            return f"生成增强样本失败: {e}"

    def run_full_pipeline(data_dir, size, train_r, val_r):
        lines = []
        try:
            cleaned = os.path.join(PROCESSED_DIR, "cleaned")
            lines.append(f"[A1] 清洗: {data_dir} → {cleaned}")
            clean_dataset(data_dir, cleaned, img_size=int(size))
            lines.append("[A1] 完成")

            test_r = round(1.0 - train_r - val_r, 2)
            if test_r <= 0:
                lines.append("[A4] 错误: 比例之和超过 1.0")
                return "\n".join(lines)
            lines.append(f"[A4] 划分: train={train_r} val={val_r} test={test_r}")
            split_dataset(cleaned, SPLITS_DIR, train_ratio=train_r, val_ratio=val_r, test_ratio=test_r)
            lines.append(f"[A4] 完成 → {SPLITS_DIR}")

            train_sample = os.path.join(SPLITS_DIR, "train")
            vis_dir = os.path.join(FIGURE_DIR, "augmentation_samples")
            generate_augmentation_samples(train_sample, vis_dir)
            lines.append(f"[A5] 增强样本 → {vis_dir}")

            lines.append("全部预处理完成！可前往「模型训练」页开始训练")
        except Exception as e:
            lines.append(f"预处理出错: {e}")
        return "\n".join(lines)

    clean_btn.click(fn=run_clean, inputs=[input_dir, img_size_sl], outputs=[preprocess_log])
    split_btn.click(fn=run_split, inputs=[input_dir, train_ratio_sl, val_ratio_sl], outputs=[preprocess_log])
    aug_btn.click(fn=run_aug, outputs=[preprocess_log])
    full_preprocess_btn.click(fn=run_full_pipeline,
                               inputs=[input_dir, img_size_sl, train_ratio_sl, val_ratio_sl],
                               outputs=[preprocess_log])


# ══════════════════════════════════════════
#  Tab 3: 图片识别
# ══════════════════════════════════════════
def build_inference_tab():
    model_choices = get_trained_models()

    with gr.Column():
        gr.Markdown("## 图片识别")

        model_dropdown = gr.Dropdown(
            choices=[m[0] for m in model_choices] if model_choices else ["无已训练模型"],
            value=model_choices[0][0] if model_choices else "无已训练模型",
            label="选择模型",
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(label="上传图片", type="numpy")
                submit_btn = gr.Button("开始识别", variant="primary", size="lg")
            with gr.Column(scale=1):
                output_img = gr.Image(label="识别结果", type="numpy")
                output_text = gr.Markdown("等待上传图片...")

    def classify(image, model_label):
        if image is None:
            return None, "请上传一张图片"
        if model_label == "无已训练模型":
            return None, "请先训练模型"

        model_path = None
        for name, path in model_choices:
            if name == model_label:
                model_path = path
                break

        model_name = model_label.split(" (")[0] if model_label else "mobilenet_v2"
        classifier = WasteClassifier(model_name, model_path)

        start = time.time()
        label, conf = classifier.predict(image)
        top3 = classifier.predict_topk(image, k=3)
        elapsed = (time.time() - start) * 1000

        import cv2
        display = image.copy()
        h, w = display.shape[:2]
        cv2.putText(display, f"{label.upper()} {conf:.1%}", (10, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
        cv2.rectangle(display, (0, 0), (w, h), (0, 255, 0), 4)

        text = f"### {label.upper()}  —  {conf:.2%}\n\n推理耗时: {elapsed:.0f} ms\n\n---\n\n**Top-3:**\n"
        for i, (cls, c) in enumerate(top3):
            bar = "█" * int(c * 20) + "░" * (20 - int(c * 20))
            text += f"{i+1}. **{cls}**: {bar} {c:.2%}\n"

        return display, text

    submit_btn.click(fn=classify, inputs=[input_img, model_dropdown], outputs=[output_img, output_text])

    gr.Markdown("---\n### 支持类别")
    gr.Dataframe(headers=["类别", "英文"], value=[[c, c] for c in CLASS_NAMES], interactive=False)


# ══════════════════════════════════════════
#  Tab 4: 模型训练
# ══════════════════════════════════════════
def build_training_tab():
    with gr.Column():
        gr.Markdown("## 模型训练")

        with gr.Row():
            model_dd = gr.Dropdown(choices=CLASSIFIER_MODELS, value="mobilenet_v2", label="模型架构")
            epochs_sl = gr.Slider(minimum=1, maximum=200, value=EPOCHS, step=1, label="训练轮数")
            lr_sl = gr.Slider(minimum=1e-5, maximum=1e-2, value=1e-3, step=1e-4, label="学习率")
            batch_sl = gr.Slider(minimum=4, maximum=128, value=64, step=4, label="批次大小")

        with gr.Row():
            start_btn = gr.Button("开始训练", variant="primary", size="lg")
            stop_btn = gr.Button("停止训练", variant="stop")

        status_box = gr.Textbox(label="训练状态", value="等待开始...", lines=1)
        log_box = gr.Textbox(label="训练日志", lines=20, max_lines=30, autoscroll=True)

        with gr.Row():
            eval_model_dd = gr.Dropdown(choices=CLASSIFIER_MODELS, value="mobilenet_v2", label="评估模型")
            eval_btn = gr.Button("测试集评估", variant="secondary")
        eval_output = gr.Textbox(label="评估结果", lines=12, max_lines=20)

    train_state = {"stop": False, "thread": None}

    def _train_thread(model_name, epochs, lr, batch_size, log_queue):
        try:
            loaders = create_dataloaders(SPLITS_DIR, batch_size=int(batch_size), num_workers=0)
            train_loader = loaders.get("train")
            val_loader = loaders.get("val")
            if not train_loader or not val_loader:
                log_queue.put("错误: 请先前往「数据预处理」页完成数据集划分")
                log_queue.put("__DONE__")
                return

            model = build_classifier(model_name)
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=float(lr), weight_decay=WEIGHT_DECAY)
            scheduler = CosineAnnealingLR(optimizer, T_max=int(epochs))
            scaler = torch.amp.GradScaler()

            train_start = time.time()
            best_acc = 0.0
            patience = 0

            for epoch in range(1, int(epochs) + 1):
                if train_state["stop"]:
                    log_queue.put("训练已手动停止")
                    return

                model.train()
                train_loss = AverageMeter()
                train_acc = AverageMeter()
                for i, (imgs, targets) in enumerate(train_loader):
                    if train_state["stop"]:
                        break
                    imgs, targets = imgs.to(DEVICE, non_blocking=True), targets.to(DEVICE, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda"):
                        outputs = model(imgs)
                        loss = criterion(outputs, targets)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    prec1 = accuracy(outputs, targets, topk=(1,))[0]
                    train_loss.update(loss.item(), imgs.size(0))
                    train_acc.update(prec1.item(), imgs.size(0))

                model.eval()
                val_loss = AverageMeter()
                val_acc = AverageMeter()
                all_preds, all_targets = [], []
                with torch.no_grad():
                    for imgs, targets in val_loader:
                        imgs, targets = imgs.to(DEVICE, non_blocking=True), targets.to(DEVICE, non_blocking=True)
                        with torch.amp.autocast("cuda"):
                            outputs = model(imgs)
                            loss = criterion(outputs, targets)
                        prec1 = accuracy(outputs, targets, topk=(1,))[0]
                        val_loss.update(loss.item(), imgs.size(0))
                        val_acc.update(prec1.item(), imgs.size(0))
                        _, preds = outputs.topk(1, 1, True, True)
                        all_preds.extend(preds.cpu().numpy().flatten())
                        all_targets.extend(targets.cpu().numpy())

                scheduler.step()
                m = compute_metrics(all_targets, all_preds)
                current_lr = optimizer.param_groups[0]["lr"]

                elapsed = format_time(time.time() - train_start)
                msg = (
                    f"Epoch {epoch:3d}/{epochs} | "
                    f"train_loss: {train_loss.avg:.4f} | train_acc: {train_acc.avg:.2f}% | "
                    f"val_loss: {val_loss.avg:.4f} | val_acc: {val_acc.avg:.2f}% | "
                    f"precision: {m['precision']:.4f} | recall: {m['recall']:.4f} | f1: {m['f1']:.4f} | "
                    f"lr: {current_lr:.6f}"
                )
                if val_acc.avg > best_acc:
                    best_acc = val_acc.avg
                    patience = 0
                    save_path = os.path.join(MODEL_DIR, f"{model_name}_best.pth")
                    torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                                "best_acc": best_acc, "metrics": m}, save_path)
                    msg += f"  ★ 最佳模型已保存 ({best_acc:.2f}%)"
                else:
                    patience += 1

                log_queue.put(msg)

                if patience >= epochs:
                    log_queue.put(f"早停触发: 连续 {epochs} 个 epoch 无提升")
                    break

            total_time = format_time(time.time() - train_start)
            log_queue.put(f"训练完成！ 耗时: {total_time} | 最佳准确率: {best_acc:.2f}%")
            # 释放 GPU 显存
            del model, optimizer, scheduler, scaler
            import gc; gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log_queue.put("__DONE__")

        except Exception as e:
            log_queue.put(f"训练出错: {e}")
            log_queue.put("__DONE__")

    def start_training(model, epochs, lr, bs):
        train_state["stop"] = False
        q = queue.Queue()
        t = threading.Thread(target=_train_thread, args=(model, epochs, lr, bs, q), daemon=True)
        train_state["thread"] = t
        t.start()

        log_lines = []
        status = f"{model} 训练中..."
        done = False
        while not done:
            try:
                line = q.get(timeout=0.5)
                if line == "__DONE__":
                    done = True
                    status = f"{model} 训练结束"
                else:
                    log_lines.append(line)
                    yield status, "\n".join(log_lines)
            except queue.Empty:
                if not t.is_alive():
                    done = True
                    status = f"{model} 训练结束"
                yield status, "\n".join(log_lines)

    def stop_training():
        train_state["stop"] = True
        return "已请求停止（下一个 epoch 完成后生效）..."

    def evaluate_on_test(model_name):
        try:
            loaders = create_dataloaders(SPLITS_DIR, batch_size=32, num_workers=0)
            test_loader = loaders.get("test")
            if not test_loader:
                return "错误: 未找到测试集，请先执行数据预处理中的「划分数据集」"

            model = build_classifier(model_name)
            best_path = os.path.join(MODEL_DIR, f"{model_name}_best.pth")
            if os.path.exists(best_path):
                ckpt = torch.load(best_path, map_location=DEVICE)
                if "model_state_dict" in ckpt:
                    model.load_state_dict(ckpt["model_state_dict"])
                else:
                    model.load_state_dict(ckpt)
                model.eval()

                from sklearn.metrics import classification_report
                all_preds, all_targets = [], []
                with torch.no_grad():
                    for imgs, targets in test_loader:
                        imgs, targets = imgs.to(DEVICE), targets.to(DEVICE)
                        outputs = model(imgs)
                        _, preds = outputs.topk(1, 1, True, True)
                        all_preds.extend(preds.cpu().numpy().flatten())
                        all_targets.extend(targets.cpu().numpy())

                m = compute_metrics(all_targets, all_preds)
                report = classification_report(all_targets, all_preds, target_names=CLASS_NAMES, zero_division=0)
                return f"模型: {model_name}\n准确率: {m['accuracy']:.4f}\n精确率: {m['precision']:.4f}\n召回率: {m['recall']:.4f}\nF1: {m['f1']:.4f}\n\n{report}"
            else:
                return f"未找到模型 {best_path}，请先训练 {model_name}"
        except Exception as e:
            return f"评估出错: {e}"

    start_btn.click(fn=start_training, inputs=[model_dd, epochs_sl, lr_sl, batch_sl],
                    outputs=[status_box, log_box])
    stop_btn.click(fn=stop_training, outputs=[status_box])
    eval_btn.click(fn=evaluate_on_test, inputs=[eval_model_dd], outputs=[eval_output])

    gr.Markdown("---\n### 模型对比")
    gr.Dataframe(
        headers=["模型", "参数量", "说明"],
        value=[
            ["mobilenet_v2", "2.3M", "轻量快速（推荐）"],
            ["shufflenet_v2_x1_0", "1.3M", "最轻量，适合端侧"],
            ["efficientnet_b0", "4.0M", "精度/速度均衡"],
            ["resnet18", "11.2M", "经典模型"],
            ["resnet50", "23.5M", "最高精度，训练慢"],
        ],
        interactive=False,
    )


# ══════════════════════════════════════════
#  Tab 5: 模型优化
# ══════════════════════════════════════════
def build_optimize_tab():
    from optimize import train_with_scheduler, compare_models, train_with_class_weights, export_model

    with gr.Column():
        gr.Markdown("## 模型优化")

        with gr.Accordion("C2: 学习率调度策略对比", open=True):
            with gr.Row():
                sched_model_dd = gr.Dropdown(choices=CLASSIFIER_MODELS, value="mobilenet_v2", label="模型")
                sched_epochs_sl = gr.Slider(minimum=10, maximum=100, value=30, step=5, label="轮数")
            with gr.Row():
                sched_btn = gr.Button("对比 Cosine vs Step", variant="primary")
            sched_output = gr.Textbox(label="调度策略结果", lines=8)

        with gr.Accordion("C3: 模型轻量化对比", open=True):
            with gr.Row():
                compare_btn = gr.Button("运行模型对比", variant="primary")
            compare_output = gr.Textbox(label="模型对比结果", lines=12)

        with gr.Accordion("C4: 类别不平衡处理", open=True):
            with gr.Row():
                cw_model_dd = gr.Dropdown(choices=CLASSIFIER_MODELS, value="mobilenet_v2", label="模型")
                cw_epochs_sl = gr.Slider(minimum=10, maximum=100, value=30, step=5, label="轮数")
            with gr.Row():
                cw_btn = gr.Button("对比加权 vs 无加权", variant="primary")
            cw_output = gr.Textbox(label="类别权重结果", lines=8)

        with gr.Accordion("C5: 导出 ONNX 模型", open=True):
            with gr.Row():
                export_model_dd = gr.Dropdown(choices=CLASSIFIER_MODELS, value="mobilenet_v2", label="模型")
            with gr.Row():
                export_btn = gr.Button("导出 ONNX", variant="primary")
            export_output = gr.Textbox(label="导出结果", lines=4)

    def _clear_gpu():
        import gc; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run_scheduler(model_name, epochs):
        try:
            _clear_gpu()
            lines = []
            for sched in ["cosine", "step"]:
                acc, _lr_hist = train_with_scheduler(model_name, SPLITS_DIR, scheduler_type=sched, epochs=int(epochs))
                lines.append(f"{sched}: Best Acc = {acc:.2f}%")
                _clear_gpu()
            return "\n".join(lines)
        except Exception as e:
            return f"调度对比出错: {e}"

    def run_compare():
        try:
            _clear_gpu()
            import io
            old_stdout = sys.stdout
            sys.stdout = buf = io.StringIO()
            compare_models(SPLITS_DIR)
            sys.stdout = old_stdout
            _clear_gpu()
            return buf.getvalue()
        except Exception as e:
            return f"模型对比出错: {e}"

    def run_class_weights(model_name, epochs):
        try:
            _clear_gpu()
            acc_w = train_with_class_weights(model_name, SPLITS_DIR, use_weights=True, epochs=int(epochs))
            _clear_gpu()
            acc_uw = train_with_class_weights(model_name, SPLITS_DIR, use_weights=False, epochs=int(epochs))
            _clear_gpu()
            return f"加权 Loss: {acc_w:.2f}% | 无加权: {acc_uw:.2f}%"
        except Exception as e:
            return f"类别权重对比出错: {e}"

    def run_export(model_name):
        try:
            _clear_gpu()
            best_path = os.path.join(MODEL_DIR, f"{model_name}_best.pth")
            if not os.path.exists(best_path):
                return f"未找到模型 {best_path}，请先训练 {model_name}"
            pth_path, onnx_path = export_model(model_name, best_path)
            _clear_gpu()
            return f"PyTorch: {pth_path}\nONNX: {onnx_path}"
        except Exception as e:
            return f"导出出错: {e}"

    sched_btn.click(fn=run_scheduler, inputs=[sched_model_dd, sched_epochs_sl], outputs=[sched_output])
    compare_btn.click(fn=run_compare, outputs=[compare_output])
    cw_btn.click(fn=run_class_weights, inputs=[cw_model_dd, cw_epochs_sl], outputs=[cw_output])
    export_btn.click(fn=run_export, inputs=[export_model_dd], outputs=[export_output])


# ══════════════════════════════════════════
#  Tab 6: 目标检测 (YOLO)
# ══════════════════════════════════════════
def build_detect_tab():
    with gr.Column():
        gr.Markdown("## YOLO 目标检测训练")

        with gr.Row():
            yolo_model_dd = gr.Dropdown(
                choices=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt"],
                value="yolov8n.pt", label="YOLO 模型")
            yolo_epochs_sl = gr.Slider(minimum=10, maximum=200, value=50, step=10, label="训练轮数")
            yolo_size_sl = gr.Slider(minimum=320, maximum=1280, value=640, step=32, label="图片尺寸")

        with gr.Row():
            yolo_data_dir = gr.Textbox(label="数据目录 (YOLO 格式)", value=os.path.join(PROCESSED_DIR, "cleaned"))
            yolo_create_btn = gr.Button("创建数据集配置", variant="secondary")

        with gr.Row():
            yolo_train_btn = gr.Button("开始训练 YOLO", variant="primary", size="lg")
            yolo_stop_btn = gr.Button("停止训练", variant="stop")

        yolo_status = gr.Textbox(label="训练状态", value="等待开始...", lines=1)
        yolo_log = gr.Textbox(label="训练日志", lines=18, max_lines=30, autoscroll=True)

    yolo_state = {"stop": False}

    def create_yolo_config(data_dir):
        try:
            from train_detector import create_yolo_dataset
            yaml_path = create_yolo_dataset(data_dir)
            return f"配置文件已创建: {yaml_path}"
        except Exception as e:
            return f"创建配置失败: {e}"

    def train_yolo_thread(model_name, epochs, imgsz, data_dir, log_queue):
        try:
            from ultralytics import YOLO
            from train_detector import create_yolo_dataset

            yaml_path = create_yolo_dataset(data_dir)
            log_queue.put(f"配置文件: {yaml_path}")

            model = YOLO(model_name)
            log_queue.put(f"加载模型: {model_name}")

            results = model.train(
                data=yaml_path,
                epochs=int(epochs),
                imgsz=int(imgsz),
                batch=16,
                device=0 if torch.cuda.is_available() else "cpu",
                project=os.path.join(LOG_DIR, "yolo"),
                name=f"train_{model_name.replace('.pt', '')}",
                patience=20,
                save=True,
                val=True,
            )
            log_queue.put(f"训练完成! mAP50={results.box.map50:.4f}, mAP50-95={results.box.map:.4f}")
            log_queue.put("__DONE__")
        except Exception as e:
            log_queue.put(f"YOLO 训练出错: {e}")
            log_queue.put("__DONE__")

    def start_yolo(model_name, epochs, imgsz, data_dir):
        yolo_state["stop"] = False
        q = queue.Queue()
        t = threading.Thread(target=train_yolo_thread, args=(model_name, epochs, imgsz, data_dir, q), daemon=True)
        t.start()

        log_lines = []
        status = f"{model_name} 训练中..."
        done = False
        while not done:
            try:
                line = q.get(timeout=1.0)
                if line == "__DONE__":
                    done = True
                    status = f"{model_name} 训练结束"
                else:
                    log_lines.append(line)
                    yield status, "\n".join(log_lines)
            except queue.Empty:
                if not t.is_alive():
                    done = True
                    status = f"{model_name} 训练结束"
                yield status, "\n".join(log_lines)

    def stop_yolo():
        yolo_state["stop"] = True
        return "已请求停止..."

    yolo_create_btn.click(fn=create_yolo_config, inputs=[yolo_data_dir], outputs=[yolo_log])
    yolo_train_btn.click(fn=start_yolo, inputs=[yolo_model_dd, yolo_epochs_sl, yolo_size_sl, yolo_data_dir],
                          outputs=[yolo_status, yolo_log])
    yolo_stop_btn.click(fn=stop_yolo, outputs=[yolo_status])


# ══════════════════════════════════════════
#  主界面
# ══════════════════════════════════════════
with gr.Blocks(title="垃圾分类识别系统") as app:
    gr.Markdown("# 垃圾分类识别系统\n基于深度学习的垃圾分类识别 —— 一站式管理：环境检测、数据预处理、图片识别、模型训练、模型优化、目标检测")

    with gr.Tab("环境检测"):
        build_env_tab()

    with gr.Tab("数据预处理"):
        build_preprocess_tab()

    with gr.Tab("图片识别"):
        build_inference_tab()

    with gr.Tab("模型训练"):
        build_training_tab()

    with gr.Tab("模型优化"):
        build_optimize_tab()

    with gr.Tab("目标检测"):
        build_detect_tab()

if __name__ == "__main__":
    import os as _os
    _os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")


    # 自动清理上次残留的端口占用
    import subprocess as _sp, platform as _pf
    _PORT = 7861
    if _pf.system() == "Windows":
        _r = _sp.run(f'netstat -ano | findstr "LISTENING" | findstr ":{_PORT}"',
                     shell=True, capture_output=True, text=True)
        if _r.stdout.strip():
            _pid = _r.stdout.strip().split()[-1]
            _sp.run(f"taskkill //F //PID {_pid}", shell=True, capture_output=True)
            print(f"已释放端口 {_PORT}")
    else:
        _r = _sp.run(f"lsof -ti:{_PORT}", shell=True, capture_output=True, text=True)
        if _r.stdout.strip():
            _sp.run(f"kill -9 {_r.stdout.strip()}", shell=True)

    print("启动垃圾分类识别 GUI ...")
    print(f"浏览器打开 http://127.0.0.1:{_PORT}")
    app.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=_PORT,
        share=False,
        inbrowser=True,
    )
