# 垃圾分类识别系统

基于深度学习的垃圾图片分类系统，使用 PyTorch + TrashNet 数据集，支持 5 类垃圾（玻璃、纸张、纸板、塑料、金属）的自动识别，提供模型训练、优化对比、推理部署、Web 界面等完整工作流。

---

## 项目信息

| 项目 | 详情 |
|------|------|
| **项目名称** | 基于深度学习的垃圾分类识别系统 |
| **技术人员** | 张竣贺 |
| **团队成员** | 何天赐、张都、马超 |
| **技术栈** | Python 3.10+ / PyTorch 2.x / OpenCV / Gradio |
| **数据集** | TrashNet（2527 张图片，6 类合并为 5 类） |
| **支持模型** | ResNet-18/50、MobileNetV2、ShuffleNetV2、EfficientNet-B0 |

---

## 一、算法原理与技术路线

### 1.1 整体流程

```
原始数据 → 数据清洗 → 标签映射 → 数据集划分 → 数据增强 → 模型训练 → 优化对比 → 模型导出 → 推理部署
```

### 1.2 模型选型

项目实现并对比了 5 种主流轻量级分类网络，均使用 ImageNet 预训练权重进行迁移学习：

| 模型 | 参数量 | 推理速度 | 适用场景 |
|------|--------|----------|----------|
| MobileNetV2 | 2.3M | 快 | 默认首选，移动端部署 |
| ShuffleNetV2 x1.0 | 1.3M | 最快 | 极致轻量化、端侧推理 |
| EfficientNet-B0 | 4.0M | 中等 | 精度与速度均衡 |
| ResNet-18 | 11.2M | 中等 | 经典基线模型 |
| ResNet-50 | 23.5M | 较慢 | 追求最高精度 |

### 1.3 关键技术点

- **迁移学习**：所有模型加载 ImageNet 预训练权重，替换最后的全连接层适配 5 分类任务
- **数据增强**：随机裁剪缩放、水平/垂直翻转、色彩抖动、随机擦除、高斯噪声、CutMix 混合增强
- **学习率调度**：支持 Cosine Annealing、Step Decay、ReduceLROnPlateau 三种策略，配合早停机制（patience=10）
- **类别不平衡处理**：基于训练集分布自动计算类别权重，加权 CrossEntropyLoss
- **模型导出**：支持 PyTorch `.pth` 格式和 ONNX 通用格式导出，便于跨平台部署

---

## 二、设备要求与环境配置

### 2.1 硬件要求

| 配置项 | 最低要求 | 推荐配置 |
|--------|----------|----------|
| 操作系统 | Windows 10 / Linux | Windows 11 |
| Python | 3.10+ | 3.12 |
| 内存 | 8 GB | 16 GB |
| 显卡 | 无（CPU 可训练） | NVIDIA GPU，6GB+ 显存 |
| CUDA | — | 12.4+ |
| 硬盘空间 | 2 GB | 5 GB |

> **性能参考**：RTX 3060 训练一轮约 20 秒，CPU 训练一轮约 4 分钟，GPU 加速比约 12 倍。

### 2.2 环境搭建

**第一步：创建虚拟环境**

```powershell
python -m venv venv
```

**第二步：激活虚拟环境**

```powershell
# Windows PowerShell
venv\Scripts\activate
```

激活成功后，终端提示符前会出现 `(venv)` 标记。

**第三步：安装 PyTorch**

```powershell
# GPU 版（CUDA 12.4）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# CPU 版（如果没有 NVIDIA 显卡）
pip install torch torchvision
```

**第四步：安装其余依赖**

```powershell
pip install -r requirements.txt
```

完整依赖清单：

| 依赖库 | 最低版本 | 用途 |
|--------|----------|------|
| torch | 2.0.0 | 深度学习框架 |
| torchvision | 0.15.0 | 视觉模型库与预训练权重 |
| ultralytics | 8.0.0 | YOLOv8 目标检测 |
| opencv-python | 4.8.0 | 图像读取与预处理 |
| matplotlib | 3.7.0 | 数据可视化 |
| numpy | 1.24.0 | 数值计算 |
| pandas | 2.0.0 | 数据处理 |
| scikit-learn | 1.3.0 | 评估指标与划分 |
| gradio | 4.0.0 | Web 交互界面 |
| streamlit | 1.25.0 | 备选 Web 界面 |
| tensorboard | 2.13.0 | 训练过程可视化 |
| pillow | 10.0.0 | 图像处理 |
| pyyaml | 6.0 | 配置文件解析 |

**第五步：验证环境**

```powershell
python verify_env.py
```

正常输出示例：
```
PyTorch 版本: 2.6.0+cu124
CUDA 可用: True
Ultralytics: 8.4.50
OpenCV: 4.13.0
环境配置完成！
```

若 `CUDA 可用: False`，说明安装的是 CPU 版本或 CUDA 版本不兼容，请返回第三步重新安装对应版本。

---

## 三、数据集说明

### 3.1 数据来源

项目使用 **TrashNet** 公开数据集，原始数据位于 `trashnet-master/trashnet-master/data/dataset-resized/dataset-resized/`。

### 3.2 类别与分布

原始数据集包含 6 个类别，经预处理后合并为 5 个类别：

| 类别 | 英文名 | 训练集 | 验证集 | 测试集 | 合计 |
|------|--------|--------|--------|--------|------|
| 玻璃 | glass | 357 | — | — | 501 |
| 纸张 | paper | 416 | — | — | 594 |
| 纸板 | cardboard | 282 | — | — | 403 |
| 塑料 | plastic | 327 | — | — | 482 |
| 金属 | metal | 301 | — | — | 410 |
| 其他垃圾 | trash | 0 | — | — | 137 |

> 注：`trash` 类别因样本量过小且类间差异大，预处理阶段已剔除。最终训练统一使用 5 分类。

### 3.3 数据预处理步骤

1. **文件命名规范化**：统一为 `类别名+编号.jpg` 格式（如 `plastic481.jpg`、`metal1.jpg`），剔除原始数据中命名不规范的杂项文件
2. **标签映射**：将 TrashNet 原始 6 类映射为 5 个统一类别
3. **数据集划分**：按 7:2:1 比例划分为训练集、验证集、测试集
4. **图像尺寸统一**：所有图片 resize 至 224×224 像素

---

## 四、项目结构

```
waste_classify/
├── src/                             ← 核心源代码
│   ├── config.py                    ← 全局配置（路径、超参、设备、分类映射）
│   ├── dataset.py                   ← 数据集类与 DataLoader 封装
│   ├── augment.py                   ← 数据增强 pipeline（7 种增强策略 + CutMix）
│   ├── data_preprocessing.py        ← 阶段A：数据清洗、标签映射、数据集划分
│   ├── train_classifier.py          ← 阶段B：分类模型训练（5 种模型 + 早停 + TensorBoard）
│   ├── train_detector.py            ← 阶段B：YOLOv8 目标检测训练（可选）
│   ├── optimize.py                  ← 阶段C：学习率调度对比 / 模型轻量化对比 /
│   │                                   类别不平衡处理 / ONNX 导出
│   ├── inference.py                 ← 阶段D：单图推理 / 批量推理 / Top-K / 摄像头实时识别
│   ├── utils.py                     ← 工具函数（计时、日志、指标计算、实验记录）
│   └── app.py                       ← 阶段D：Gradio / Streamlit Web 交互界面
├── run_all.py                       ← 一键执行入口（命令行参数控制全流程）
├── verify_env.py                    ← 环境检查脚本
├── requirements.txt                 ← Python 依赖清单
├── data/
│   └── splits/                      ← 划分后的训练/验证/测试集（按类别子目录存放）
│       ├── train/
│       │   ├── glass/
│       │   ├── paper/
│       │   ├── cardboard/
│       │   ├── plastic/
│       │   └── metal/
│       ├── val/
│       └── test/
├── trashnet-master/                 ← TrashNet 原始数据集
├── outputs/                         ← 输出产物
│   ├── models/                      ← 训练好的模型权重（.pth / .onnx）
│   ├── logs/                        ← TensorBoard 日志与实验记录（JSON）
│   └── figures/                     ← 数据增强效果可视化样本
├── reports/                         ← 结课报告与汇报材料
│   ├── 结课报告_模板.md
│   ├── PPT大纲.md
│   └── 实验记录表_模板.md
└── venv/                            ← Python 虚拟环境（不纳入版本控制）
```

---

## 五、使用指南

### 5.1 一键运行全流程

```powershell
# 预处理 → 训练 → 优化对比 → 导出模型（一气呵成）
python run_all.py --phase all --epochs 50
```

### 5.2 分阶段执行

**阶段 A：数据预处理（仅需执行一次）**

```powershell
python run_all.py --phase a
```

执行内容：读取原始 TrashNet 数据 → 文件命名规范化 → 标签映射 → 按 7:2:1 划分 train/val/test。

**阶段 B：模型训练**

```powershell
# 训练 MobileNetV2（推荐），50 轮
python run_all.py --phase b --model mobilenet_v2 --epochs 50

# 训练其他模型
python run_all.py --phase b --model resnet18      # ResNet-18
python run_all.py --phase b --model resnet50      # ResNet-50
python run_all.py --phase b --model shufflenet_v2_x1_0  # ShuffleNetV2
python run_all.py --phase b --model efficientnet_b0     # EfficientNet-B0

# 不指定 --model 则依次训练全部 5 个模型
python run_all.py --phase b --epochs 50
```

训练过程中自动启用：
- Cosine Annealing 学习率衰减
- Early Stopping（连续 10 轮验证集准确率无提升则终止）
- TensorBoard 日志记录
- 每次验证集最佳准确率时自动保存模型权重至 `outputs/models/{model_name}_best.pth`

**阶段 C：模型优化与对比**

```powershell
python run_all.py --phase c
```

执行内容：
- C2：学习率调度策略对比（Cosine vs Step）
- C3：模型轻量化对比（参数量、推理速度、精度权衡）
- C4：类别不平衡处理（加权 Loss vs 无加权）
- C5：导出最优模型为 `.onnx` 格式

**阶段 D：推理部署**

```powershell
# 单张图片识别
python run_all.py --phase infer --image test.jpg

# 启动 Web 界面（Gradio）
python run_all.py --phase app

# 启动 Web 界面（Streamlit）
python run_all.py --phase app --interface streamlit
```

### 5.3 修改训练参数

**方法一：命令行传参（推荐，灵活）**

```powershell
python run_all.py --phase b --epochs 30    # 快速验证
python run_all.py --phase b --epochs 100   # 完整训练
```

**方法二：修改配置文件**

编辑 `src/config.py`，调整以下参数后直接运行即可：

```python
EPOCHS = 50            # 训练轮数
BATCH_SIZE = 64        # 批大小（6GB 显存安全值）
LEARNING_RATE = 1e-3   # 初始学习率
IMG_SIZE = 224         # 输入图片尺寸
```

### 5.4 查看训练过程

使用 TensorBoard 可视化训练曲线：

```powershell
tensorboard --logdir outputs/logs
```

浏览器打开 `http://localhost:6006`，可查看 loss 曲线、准确率曲线、计算图等。

### 5.5 终止与恢复

- 训练过程中按 `Ctrl + C` 即可安全终止
- 每次验证集准确率创新高时自动保存 checkpoint，不会丢失之前的最佳模型
- 如终端卡住无响应，再次 `Ctrl + C` 或直接关闭窗口，已保存的模型不受影响

---

## 六、Python API 调用

### 6.1 单张图片识别

```python
import sys
sys.path.insert(0, 'src')
from inference import WasteClassifier

classifier = WasteClassifier("mobilenet_v2", "outputs/models/mobilenet_v2_best.pth")

label, confidence = classifier.predict("test.jpg")
print(f"类别: {label}，置信度: {confidence:.2%}")
# 输出: 类别: plastic，置信度: 95.32%
```

### 6.2 Top-K 预测

```python
top3 = classifier.predict_topk("test.jpg", k=3)
for i, (cls_name, conf) in enumerate(top3):
    print(f"  Top-{i+1}: {cls_name} ({conf:.2%})")
```

### 6.3 批量推理

```python
images = ["img1.jpg", "img2.jpg", "img3.jpg"]
results = classifier.predict_batch(images)
for path, (label, conf) in zip(images, results):
    print(f"{path} → {label} ({conf:.2%})")
```

### 6.4 摄像头实时识别

```python
from inference import CameraClassifier

cam = CameraClassifier("mobilenet_v2", "outputs/models/mobilenet_v2_best.pth")
cam.run_loop()  # 按 Q 键退出
```

---

## 七、Web 交互界面

### 7.1 Gradio 界面（推荐）

```powershell
python run_all.py --phase app
```

功能特性：
- 拖拽或上传图片，即时返回分类结果与置信度
- 显示 Top-3 预测概率柱状图
- 支持批量上传多张图片
- 浏览器自动打开 `http://localhost:7860`

### 7.2 Streamlit 界面（备选）

```powershell
python run_all.py --phase app --interface streamlit
```

### 7.3 直接启动 GUI

```powershell
# 默认启动（Gradio + MobileNetV2）
python src/app.py

# 指定模型
python src/app.py --model resnet18

# 指定自定义权重文件
python src/app.py --weights outputs/models/mobilenet_v2_best.pth

# 使用 Streamlit 界面
python src/app.py --interface streamlit
```

浏览器自动打开 `http://localhost:7860`，上传图片即可识别。

### 7.4 Python API 启动

```python
from app import run_app
run_app(interface="gradio", model_name="mobilenet_v2")
```

---

## 八、实验记录与报告

项目在 `reports/` 目录下提供了完整的实验记录模板：

| 文件 | 用途 |
|------|------|
| `结课报告_模板.md` | 结课报告撰写模板，包含背景、方法、实验、结论等章节 |
| `PPT大纲.md` | 答辩/汇报 PPT 大纲 |
| `实验记录表_模板.md` | 结构化实验记录表（模型、参数、指标、对比） |

训练日志自动记录在 `outputs/logs/` 中，包含每次实验的配置参数和最终指标，便于撰写报告时回溯实验。

---

## 九、常见问题

**Q: 运行报 `ModuleNotFoundError: No module named 'xxx'`**

```powershell
pip install -r requirements.txt
```

**Q: 训练时出现 CUDA Out of Memory**

将 `src/config.py` 中的 `BATCH_SIZE` 减小：

```python
BATCH_SIZE = 16   # 原来是 64，显存不足时改小
```

**Q: 如何切换到 CPU 训练**

修改 `src/config.py`：

```python
DEVICE = torch.device("cpu")
```

**Q: 训练好的模型保存在哪里**

`outputs/models/` 目录下：
- `{model}_best.pth` — 验证集最佳准确率时的 PyTorch 权重
- `{model}_final.pth` — 最终导出的 PyTorch 模型
- `{model}_final.onnx` — ONNX 通用格式模型

**Q: 数据目录不存在怎么办**

确保原始数据集位于以下路径之一（`config.py` 自动检测）：
- `data/raw/trashnet/`
- `trashnet-master/trashnet-master/data/dataset-resized/dataset-resized/`
