"""垃圾分类识别 GUI —— 图片识别 + 摄像头识别 + 模型训练 + 模型优化 + 环境检测"""
import sys
import os
import time
import threading
import queue

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_SCRIPT_DIR, "src"))
os.chdir(_SCRIPT_DIR)


# ─── Windows DLL 加载防中断导入 ───────────────────────
# Windows Defender / 杀软扫描 DLL 时可能引发 KeyboardInterrupt，
# 这里做有限重试，每次重试前清理 sys.modules 中已加载的部分。
def _safe_import(import_cb, module_names, max_retry=3):
    """安全导入：捕获 KeyboardInterrupt，清理模块缓存后重试"""
    for attempt in range(1, max_retry + 1):
        try:
            import_cb()
            return True
        except KeyboardInterrupt:
            print(f"  [!] 导入被中断 (重试 {attempt}/{max_retry})...")
            # 清理部分导入的模块
            for mod_name in list(sys.modules):
                if any(mod_name.startswith(n) for n in module_names):
                    del sys.modules[mod_name]
            time.sleep(0.5)
            continue
    # 最后一次尝试不带 try，让异常自然传播
    print(f"  [✗] 导入失败 ({max_retry} 次重试后)")
    import_cb()
    return True


# ─── 全部模块导入（用 global 声明使顶层可用） ──
def _import_all():
    global torch, nn, optim, CosineAnnealingLR, StepLR, ReduceLROnPlateau
    global gr, WasteClassifier, estimate_uncertainty, _MAX_ENTROPY
    global create_dataloaders, build_classifier, train_one_epoch, validate, evaluate_model, load_classifier_weights
    global AverageMeter, accuracy, compute_metrics, format_time
    global CLASS_NAMES, CLASSIFIER_MODELS, SPLITS_DIR, EPOCHS, DEVICE, WEIGHT_DECAY
    global RAW_DIR, PROCESSED_DIR, MODEL_DIR, LOG_DIR, FIGURE_DIR, IMG_SIZE, NUM_CLASSES

    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau

    import gradio as gr
    from config import CLASS_NAMES, CLASSIFIER_MODELS, SPLITS_DIR, EPOCHS, DEVICE, WEIGHT_DECAY
    from config import RAW_DIR, PROCESSED_DIR, MODEL_DIR, LOG_DIR, FIGURE_DIR, IMG_SIZE, NUM_CLASSES
    from inference import WasteClassifier, estimate_uncertainty, _MAX_ENTROPY
    from dataset import create_dataloaders
    from train_classifier import build_classifier, train_one_epoch, validate, evaluate_model, load_classifier_weights
    from utils import AverageMeter, accuracy, compute_metrics, format_time


# torch 和 gradio 涉及 DLL 加载，分组重试
_safe_import(
    lambda: [__import__('torch'), __import__('torch.nn')],
    module_names=['torch'],
    max_retry=3,
)
_safe_import(
    lambda: _import_all(),
    module_names=['torch', 'gradio', 'fastapi', 'pydantic', 'uvicorn', 'starlette',
                  'config', 'inference', 'dataset', 'train_classifier', 'utils'],
    max_retry=3,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "outputs", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# 清理旧 epoch 快照文件（只保留 _best.pth）
for _f in os.listdir(MODEL_DIR):
    if _f.endswith(".pth") and "_best" not in _f and "_final" not in _f:
        try:
            os.remove(os.path.join(MODEL_DIR, _f))
            print(f"清理旧快照: {_f}")
        except Exception:
            pass


def get_trained_models():
    """获取所有已训练模型，只显示 _best.pth，附带最高准确率"""
    models = []
    if not os.path.isdir(MODEL_DIR):
        return models
    for f in sorted(os.listdir(MODEL_DIR), reverse=True):
        if not f.endswith("_best.pth"):
            continue
        path = os.path.join(MODEL_DIR, f)
        size_mb = os.path.getsize(path) / (1024 * 1024)
        extra = ""
        try:
            ckpt = torch.load(path, map_location="cpu")
            if "best_acc" in ckpt:
                extra = f" {ckpt['best_acc']:.1f}%"
        except Exception:
            pass
        name = f.replace("_best.pth", "")
        models.append((f"{name} [🏆 {extra}] ({size_mb:.1f}MB)" if extra else f"{name} ({size_mb:.1f}MB)", path))
    return models


def extract_model_name(model_label, model_choices_list):
    """从下拉列表文本或模型路径中提取纯模型架构名（如 resnet50 / mobilenet_v2）"""
    import re
    # 根据 label 找 path
    path = None
    for name, p in model_choices_list:
        if name == model_label:
            path = p
            break
    if path:
        fname = os.path.basename(path)
        for suffix in ["_best.pth", "_final.pth", ".pth"]:
            fname = fname.replace(suffix, "")
        fname = re.sub(r'_epoch\d+_.*', '', fname)
        return fname, path
    # 兜底：从 label 文本提取
    raw = model_label.split(" (")[0].split(" Acc")[0].replace(" [best]", "")
    return raw, None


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
#  Tab 2: 图片识别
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

        conf_threshold = gr.Slider(
            minimum=0.0, maximum=1.0, value=0.5, step=0.05,
            label="置信度阈值 (低于此值显示为「未知垃圾」)"
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(label="上传图片", type="numpy")
                submit_btn = gr.Button("开始识别", variant="primary", size="lg")
            with gr.Column(scale=1):
                output_img = gr.Image(label="识别结果", type="numpy")
                output_text = gr.Markdown("等待上传图片...")

    def classify(image, model_label, threshold):
        if image is None:
            return None, "请上传一张图片"
        if model_label == "无已训练模型":
            return None, "请先训练模型"

        model_name, model_path = extract_model_name(model_label, model_choices)
        classifier = WasteClassifier(model_name, model_path)

        start = time.time()
        # ★★ 带阈值推理 ★★
        label, conf = classifier.predict(image, confidence_threshold=threshold)
        top3, uncertainty = classifier.predict_topk(image, k=3)
        elapsed = (time.time() - start) * 1000

        import cv2
        display = image.copy()
        h, w = display.shape[:2]

        is_unknown = label == "unknown"
        color = (0, 0, 255) if is_unknown else (0, 255, 0)
        display_label = "❓ 未知垃圾" if is_unknown else label.upper()

        cv2.putText(display, f"{display_label} {conf:.1%}", (10, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
        cv2.rectangle(display, (0, 0), (w, h), color, 4)

        text = f"### {display_label}  —  {conf:.2%}\n\n推理耗时: {elapsed:.0f} ms\n\n"
        text += f"**不确定性指标:**\n"
        text += f"- 信息熵: {uncertainty['entropy']:.4f} / {_MAX_ENTROPY:.4f}\n"
        text += f"- 概率间距: {uncertainty['margin']:.4f}\n"
        ent_pct = min(uncertainty['entropy'] / _MAX_ENTROPY * 100, 100)
        if ent_pct > 70:
            text += f"- ⚠️ 高不确定性（熵占比 {ent_pct:.0f}%），可能是未见过的垃圾\n"
        text += "\n---\n\n**Top-3:**\n"
        for i, (cls, c) in enumerate(top3):
            bar = "█" * int(c * 20) + "░" * (20 - int(c * 20))
            text += f"{i+1}. **{cls}**: {bar} {c:.2%}\n"

        return display, text

    submit_btn.click(fn=classify,
                     inputs=[input_img, model_dropdown, conf_threshold],
                     outputs=[output_img, output_text])

    gr.Markdown("---\n### 支持类别")
    gr.Dataframe(headers=["类别", "英文"], value=[[c, c] for c in CLASS_NAMES], interactive=False)


# ══════════════════════════════════════════
#  Tab 3.5: 摄像头识别（新增）
# ══════════════════════════════════════════
def build_camera_tab():
    model_choices = get_trained_models()

    with gr.Column():
        gr.Markdown("## 📷 实时摄像头识别")
        gr.Markdown("打开摄像头实时识别垃圾，低置信度自动标记为「未知垃圾」")

        with gr.Row():
            cam_model_dd = gr.Dropdown(
                choices=[m[0] for m in model_choices] if model_choices else ["无已训练模型"],
                value=model_choices[0][0] if model_choices else "无已训练模型",
                label="选择模型",
                scale=2,
            )
            cam_threshold = gr.Slider(
                minimum=0.0, maximum=1.0, value=0.5, step=0.05,
                label="置信度阈值", scale=1,
            )

        with gr.Row():
            cam_id = gr.Number(value=0, label="摄像头编号 (0=默认)", minimum=0, maximum=10, step=1, scale=1)
            test_cam_btn = gr.Button("📷 检测摄像头", variant="secondary", scale=1)

        with gr.Row():
            start_cam_btn = gr.Button("▶ 打开摄像头", variant="primary", size="lg")
            stop_cam_btn = gr.Button("⏹ 关闭摄像头", variant="stop")

        cam_output = gr.Image(label="摄像头画面", height=480, type="numpy")
        cam_info = gr.Markdown("点击「打开摄像头」开始实时识别")

    # 摄像头状态（用全局变量保持跨函数状态）
    _camera_state = {"cap": None, "active": False, "fps": 0.0}

    def camera_worker(model_label, threshold, camera_id, log_queue):
        """在独立线程中运行摄像头循环"""
        import cv2  # 线程内导入，避免模块级导入冲突
        try:
            # 处理无模型情况
            if model_label == "无已训练模型" or not model_choices:
                log_queue.put("__ERROR__请先训练一个模型")
                _camera_state["active"] = False
                return

            model_name_clean, model_path = extract_model_name(model_label, model_choices)
            if not model_path:
                # 尝试用第一个可用模型
                if model_choices:
                    model_path = model_choices[0][1]
                    model_name_clean = model_choices[0][0].split(" [")[0]
                else:
                    log_queue.put("__ERROR__没有可用模型，请先训练")
                    _camera_state["active"] = False
                    return

            classifier = WasteClassifier(model_name_clean, model_path)
            log_queue.put(("info", "", f"正在打开摄像头 #{camera_id}..."))
            cap = cv2.VideoCapture(int(camera_id))
            if not cap.isOpened():
                _camera_state["active"] = False
                log_queue.put("__ERROR__无法打开摄像头")
                return

            _camera_state["cap"] = cap
            # 重要：摄像头已就绪，允许主循环开始读取帧
            _camera_state["active"] = True

            # ★ 实时优化：不每帧推理，跳帧只更新标签，画面保持流畅 ★
            _last_label = "等待识别..."
            _last_conf = 0.0
            _last_is_unknown = False
            skip_counter = 0
            SKIP_N = 3      # 每 3 帧推理一次，其余帧直接显示上次结果

            frame_count = 0
            fps_timer = time.time()

            while _camera_state["active"]:
                ret, frame = cap.read()
                if not ret:
                    continue

                skip_counter += 1
                do_inference = (skip_counter % SKIP_N == 0)

                if do_inference:
                    # 推理（慢操作）
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    label, conf = classifier.predict(frame_rgb, confidence_threshold=threshold)
                    _last_label = label
                    _last_conf = conf
                    _last_is_unknown = (label == "unknown")
                else:
                    label = _last_label
                    conf = _last_conf

                # 画框（每帧都画，用上次分类结果）
                is_unknown = (label == "unknown") or _last_is_unknown
                color = (0, 0, 255) if is_unknown else (0, 255, 0)
                display_label = "❓ unknown" if is_unknown else label.upper()
                cv2.putText(frame, f"{display_label} {conf:.1%}", (10, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 2)
                cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), color, 4)

                # FPS 统计
                frame_count += 1
                if frame_count >= 10:
                    elapsed = time.time() - fps_timer
                    _camera_state["fps"] = frame_count / elapsed
                    frame_count = 0
                    fps_timer = time.time()

                cv2.putText(frame, f"FPS: {_camera_state['fps']:.1f}", (10, frame.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

                # 发帧到主线程（颜色转换一次）
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                log_queue.put(("frame", frame_rgb,
                               f"{display_label} {conf:.1%} | {_camera_state['fps']:.1f} FPS"))

            cap.release()
            _camera_state["cap"] = None
            log_queue.put("__DONE__")
        except Exception as e:
            log_queue.put(f"__ERROR__{e}")

    def test_camera(camera_id):
        """测试摄像头是否能打开"""
        try:
            import cv2
            cap = cv2.VideoCapture(int(camera_id))
            if cap.isOpened():
                ret, frame = cap.read()
                cap.release()
                if ret:
                    h, w = frame.shape[:2]
                    return f"✅ 摄像头 #{camera_id} 正常 (分辨率 {w}x{h})"
                return f"❌ 摄像头 #{camera_id} 可打开但无法读取画面"
            return f"❌ 摄像头 #{camera_id} 无法打开\n请检查: 1)摄像头是否被其他程序占用 2)试试编号 0/1/2"
        except Exception as e:
            return f"❌ 摄像头检测出错: {e}"

    def start_camera(model_name, threshold, camera_id):
        if _camera_state["active"]:
            return None, "摄像头已运行中"

        # ★★★ 先设 active=True，再启线程，避免竞态条件 ★★★
        _camera_state["active"] = True
        q = queue.Queue()
        t = threading.Thread(target=camera_worker, args=(model_name, threshold, camera_id, q), daemon=True)
        t.start()

        # 逐帧读取并 yield 给 Gradio
        last_frame = None
        last_info = "正在启动摄像头..."
        # 等一会儿让摄像头打开
        for _ in range(20):  # 最多等 1 秒
            try:
                msg = q.get(timeout=0.05)
                if isinstance(msg, tuple) and msg[0] == "info":
                    last_info = msg[2]
                elif msg.startswith("__ERROR__"):
                    _camera_state["active"] = False
                    last_info = msg.replace("__ERROR__", "❌ 错误: ")
                    yield last_frame, last_info
                    return
            except Exception:
                pass
            if _camera_state["active"] and _camera_state.get("cap"):
                break

        # 如果等了 1 秒摄像头还没就绪，提示错误
        if not _camera_state.get("cap") and _camera_state["active"]:
            # 检查 worker 线程是否还活着
            if not t.is_alive():
                _camera_state["active"] = False
                yield last_frame, "❌ 摄像头线程已退出，请检查错误信息"
                return

        while _camera_state["active"]:
            try:
                msg = q.get(timeout=0.05)
                if msg is None:
                    continue
                if isinstance(msg, tuple) and msg[0] == "frame":
                    last_frame = msg[1]
                    last_info = msg[2]
                elif isinstance(msg, tuple) and msg[0] == "info":
                    last_info = msg[2]
                elif msg == "__DONE__":
                    _camera_state["active"] = False
                elif msg.startswith("__ERROR__"):
                    last_info = msg.replace("__ERROR__", "❌ 错误: ")
                    _camera_state["active"] = False
            except Exception:
                pass
            yield last_frame, last_info

        yield last_frame, "摄像头已关闭"

    def stop_camera():
        _camera_state["active"] = False
        if _camera_state["cap"]:
            _camera_state["cap"].release()
            _camera_state["cap"] = None
        return None, "摄像头已关闭"

    start_cam_btn.click(
        fn=start_camera,
        inputs=[cam_model_dd, cam_threshold, cam_id],
        outputs=[cam_output, cam_info],
    )
    stop_cam_btn.click(
        fn=stop_camera,
        outputs=[cam_output, cam_info],
    )
    test_cam_btn.click(
        fn=test_camera,
        inputs=[cam_id],
        outputs=[cam_info],
    )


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

        with gr.Accordion("⚡ 泛化优化选项", open=False):
            gr.Markdown("**小数据场景下（如 TrashNet 仅 ~2500 张），以下设置可显著提升模型对真实新图片的泛化能力**")
            with gr.Row():
                freeze_backbone_cb = gr.Checkbox(
                    label="冻结骨干网络（仅训练分类头，小数据集防过拟合）", value=False)
                dropout_sl = gr.Slider(
                    minimum=0.0, maximum=0.7, value=0.3, step=0.05,
                    label="Dropout 比例（随机丢弃防过拟合）")
            with gr.Row():
                use_tta_cb = gr.Checkbox(
                    label="测试时增强 TTA（推理时多图变换投票，提精度但慢~3倍）", value=False)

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

    def _load_baseline_acc(model_name):
        """加载磁盘上已有 best 模型的准确率，作为本次训练的基准"""
        best_path = os.path.join(MODEL_DIR, f"{model_name}_best.pth")
        if os.path.exists(best_path):
            try:
                ckpt = torch.load(best_path, map_location="cpu")
                if "best_acc" in ckpt:
                    return ckpt["best_acc"]
            except Exception:
                pass
        return 0.0

    def get_best_path(model_name):
        return os.path.join(MODEL_DIR, f"{model_name}_best.pth")

    def _train_thread(model_name, epochs, lr, batch_size, dropout_rate, freeze_backbone, log_queue):
        try:
            loaders = create_dataloaders(SPLITS_DIR, batch_size=int(batch_size), num_workers=0)
            train_loader = loaders.get("train")
            val_loader = loaders.get("val")
            if not train_loader or not val_loader:
                log_queue.put("错误: 未找到训练/验证数据集 (data/splits/train, data/splits/val)")
                log_queue.put("__DONE__")
                return

            model = build_classifier(model_name, dropout=dropout_rate)
            log_queue.put(f"模型: {model_name} | Dropout={dropout_rate} | 冻结骨干={freeze_backbone}")
            # ★ Label Smoothing 提升泛化能力 + 冻结骨干防过拟合
            if freeze_backbone:
                from train_classifier import freeze_backbone as _freeze
                _freeze(model, model_name)
            criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
            optimizer = optim.Adam(model.parameters(), lr=float(lr), weight_decay=WEIGHT_DECAY)
            scheduler = CosineAnnealingLR(optimizer, T_max=int(epochs))
            scaler = torch.amp.GradScaler()

            train_start = time.time()
            # ★★★ 关键修复：从磁盘加载已有模型精度作为基准，避免新模型覆盖旧的更好模型 ★★★
            best_acc = _load_baseline_acc(model_name)
            if best_acc > 0:
                log_queue.put(f"检测到已有最佳模型 (Acc={best_acc:.2f}%)，将以此为基准")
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
                    # ★ 只保存最高准确率的模型，覆盖旧的 best
                    save_path = get_best_path(model_name)
                    torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                                "best_acc": best_acc, "metrics": m}, save_path)
                    msg += f"  ★ 新最高准确率: {best_acc:.2f}%"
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

    def start_training(model, epochs, lr, bs, dropout_rate, freeze_backbone):
        train_state["stop"] = False
        q = queue.Queue()
        t = threading.Thread(
            target=_train_thread,
            args=(model, epochs, lr, bs, dropout_rate, freeze_backbone, q),
            daemon=True)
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

            model = build_classifier(model_name, dropout=0.0)
            best_path = os.path.join(MODEL_DIR, f"{model_name}_best.pth")
            if os.path.exists(best_path):
                ckpt = torch.load(best_path, map_location=DEVICE)
                state_dict = ckpt.get("model_state_dict", ckpt)
                load_classifier_weights(model, state_dict, strict=False)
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

    start_btn.click(fn=start_training,
                    inputs=[model_dd, epochs_sl, lr_sl, batch_sl, dropout_sl, freeze_backbone_cb],
                    outputs=[status_box, log_box])
    stop_btn.click(fn=stop_training, outputs=[status_box])
    eval_btn.click(fn=evaluate_on_test, inputs=[eval_model_dd], outputs=[eval_output])

    gr.Markdown(
        "---\n**当前训练配置:** Label Smoothing=0.1  |  增强: RandomResizedCrop+Flip+Rotation+ColorJitter  |  调度: CosineAnnealing  |  Dropout+冻结骨干可选"
    )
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
#  主界面（简化版）
# ══════════════════════════════════════════
with gr.Blocks(title="垃圾分类识别系统") as app:
    gr.Markdown("# ♻️ 垃圾分类识别系统\n上传图片或使用摄像头实时识别垃圾类别，支持模型训练与优化")

    with gr.Tab("📷 图片识别"):
        build_inference_tab()

    with gr.Tab("🎥 摄像头识别"):
        build_camera_tab()

    with gr.Tab("⚙️ 模型训练"):
        build_training_tab()

    with gr.Tab("📊 模型优化"):
        build_optimize_tab()

    with gr.Tab("🔍 环境检测"):
        build_env_tab()

if __name__ == "__main__":
    import os as _os
    _os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")


    # 自动清理上次残留的端口占用
    import subprocess as _sp, platform as _pf, socket as _socket
    _PORT = 7861

    # 先检查端口是否真的被占用
    _port_in_use = False
    with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as _s:
        _port_in_use = (_s.connect_ex(('127.0.0.1', _PORT)) == 0)

    if _port_in_use:
        if _pf.system() == "Windows":
            _r = _sp.run(f'netstat -ano | findstr "LISTENING" | findstr ":{_PORT}"',
                         shell=True, capture_output=True, text=True)
            if _r.stdout.strip():
                for _line in _r.stdout.strip().splitlines():
                    _parts = _line.strip().split()
                    if _parts:
                        _pid = _parts[-1]
                        _sp.run(f"taskkill /F /PID {_pid}", shell=True,
                                capture_output=True, text=True)
                        print(f"已终止进程 PID {_pid}，释放端口 {_PORT}")
        else:
            _r = _sp.run(f"lsof -ti:{_PORT}", shell=True, capture_output=True, text=True)
            if _r.stdout.strip():
                _sp.run(f"kill -9 {_r.stdout.strip()}", shell=True)
        time.sleep(1)  # 给系统时间释放端口

    print("启动垃圾分类识别 GUI ...")
    print(f"浏览器打开 http://127.0.0.1:{_PORT}")
    app.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=_PORT,
        share=False,
        inbrowser=True,
    )
