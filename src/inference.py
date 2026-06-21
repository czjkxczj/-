"""阶段D：推理接口封装 —— 输入图片 → 输出类别 + 置信度"""
import os
import sys
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DEVICE, NUM_CLASSES, CLASS_NAMES, IMG_SIZE, MODEL_DIR
from train_classifier import build_classifier, load_classifier_weights


# ─── 温度缩放 ─────────────────────────────────────────
class TemperatureScaler:
    """用验证集学习一个温度参数 T，校准 softmax 概率"""
    def __init__(self, T=1.0):
        self.T = torch.tensor(T, requires_grad=True)

    def scale(self, logits):
        return logits / self.T

    def fit(self, logits_list, targets_list, max_iter=100, lr=0.01):
        """最小化负对数似然来学习温度"""
        optimizer = torch.optim.LBFGS([self.T], lr=lr, max_iter=max_iter)
        nll_loss = nn.CrossEntropyLoss()

        def closure():
            optimizer.zero_grad()
            total_loss = 0
            for logits, targets in zip(logits_list, targets_list):
                scaled = self.scale(logits)
                total_loss += nll_loss(scaled, targets)
            total_loss /= len(logits_list)
            total_loss.backward()
            return total_loss

        optimizer.step(closure)
        return self.T.item()


def estimate_uncertainty(probs: torch.Tensor) -> dict:
    """估计预测不确定性

    Returns:
        confidence: 最大概率
        entropy: 信息熵（越高越不确定）
        margin: 最大概率与第二大概率的差值
    """
    top2_probs, _ = torch.topk(probs, 2, dim=1)
    confidence = top2_probs[0, 0].item()
    entropy = -torch.sum(probs * torch.log(probs + 1e-12), dim=1)[0].item()
    margin = (top2_probs[0, 0] - top2_probs[0, 1]).item()
    return {
        "confidence": confidence,
        "entropy": entropy,
        "margin": margin,
    }


# 归一化最大熵（用于 5 类）
_MAX_ENTROPY = -np.log(1.0 / 5.0)  # ≈ 1.609


# ─── 测试时增强 (TTA) ────────────────────────────────
_TTA_TRANSFORMS = [
    lambda img: img,                                     # 原图
    lambda img: cv2.flip(img, 1),                        # 水平翻转
    lambda img: cv2.flip(img, 0),                        # 垂直翻转
    lambda img: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),# 旋转90°
    lambda img: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),  # 旋转-90°
]


def tta_predict(classifier, image, confidence_threshold=0.0):
    """测试时增强：对同一张图做多种变换后投票，提升泛化准确率"""
    if isinstance(image, str):
        img = cv2.imread(image)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    all_probs = []
    for aug_fn in _TTA_TRANSFORMS:
        aug_img = aug_fn(img)
        tensor = classifier.transform(aug_img).unsqueeze(0).to(classifier.device)
        with torch.no_grad():
            output = classifier.model(tensor)
            probs = F.softmax(output, dim=1)
            all_probs.append(probs.cpu().numpy())

    # 平均概率
    avg_probs = np.mean(all_probs, axis=0).squeeze()
    pred_idx = np.argmax(avg_probs)
    confidence = float(avg_probs[pred_idx])
    class_name = CLASS_NAMES[pred_idx]

    if confidence < confidence_threshold:
        class_name = "unknown"

    return class_name, confidence


class WasteClassifier:
    """垃圾分类推理器

    用法:
        classifier = WasteClassifier("mobilenet_v2", "path/to/model.pth")
        label, confidence = classifier.predict("path/to/image.jpg")
    """

    def __init__(self, model_name="mobilenet_v2", model_path=None, device=None):
        self.model_name = model_name
        self.device = device or DEVICE

        self.model = build_classifier(model_name, pretrained=False)
        if model_path and os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location=self.device)
            if "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            load_classifier_weights(self.model, state_dict, strict=False)
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def predict(self, image, confidence_threshold=0.0):
        """单张图片推理

        Args:
            image: 文件路径 (str) 或 numpy array (H, W, 3) BGR
            confidence_threshold: 置信度阈值，低于此值返回 "unknown"

        Returns:
            (class_name, confidence): 类别名称和置信度
        """
        if isinstance(image, str):
            img = cv2.imread(image)
            if img is None:
                raise FileNotFoundError(f"无法读取图片: {image}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        tensor = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(tensor)
            probs = F.softmax(output, dim=1)
            confidence, pred_idx = torch.max(probs, 1)

        class_name = CLASS_NAMES[pred_idx.item()]
        confidence_val = confidence.item()

        # 置信度阈值检测 —— 低置信度 = 非库内垃圾
        if confidence_val < confidence_threshold:
            return "unknown", confidence_val

        return class_name, confidence_val

    def predict_batch(self, images):
        """批量推理

        Args:
            images: list of paths or list of numpy arrays

        Returns:
            list of (class_name, confidence)
        """
        results = []
        for img in images:
            results.append(self.predict(img))
        return results

    def predict_topk(self, image, k=3):
        """Top-K 预测 + 不确定性"""
        if isinstance(image, str):
            img = cv2.imread(image)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        tensor = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(tensor)
            probs = F.softmax(output, dim=1)
            topk_probs, topk_indices = torch.topk(probs, k, dim=1)

        results = []
        for i in range(k):
            class_name = CLASS_NAMES[topk_indices[0][i].item()]
            conf = topk_probs[0][i].item()
            results.append((class_name, conf))

        uncertainty = estimate_uncertainty(probs)

        return results, uncertainty


class CameraClassifier:
    """实时摄像头垃圾分类"""

    def __init__(self, model_name="mobilenet_v2", model_path=None):
        self.classifier = WasteClassifier(model_name, model_path)
        self.cap = None

    def start(self, camera_id=0):
        """打开摄像头"""
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 {camera_id}")
        print(f"摄像头 {camera_id} 已打开，按 'q' 退出")

    def run_frame(self, confidence_threshold=0.0):
        """处理一帧

        Returns:
            (frame, label, confidence, uncertainty_dict)
        """
        if self.cap is None:
            raise RuntimeError("请先调用 start()")

        ret, frame = self.cap.read()
        if not ret:
            return None, None, None, {}

        label, conf = self.classifier.predict(frame, confidence_threshold=confidence_threshold)
        _, uncertainty = self.classifier.predict_topk(frame, k=3)
        return frame, label, conf, uncertainty

    def run_loop(self, confidence_threshold=0.0):
        """摄像头实时推理循环"""
        self.start()

        unknown_count = 0
        total_count = 0

        while True:
            frame, label, conf, uncertainty = self.run_frame(confidence_threshold=confidence_threshold)

            if frame is not None:
                total_count += 1
                if label == "unknown":
                    unknown_count += 1

                display = frame.copy()
                color = (0, 0, 255) if label == "unknown" else (0, 255, 0)
                text = f"{label}: {conf:.2%}"
                cv2.putText(display, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, color, 2)
                # 显示不确定度
                ent = uncertainty.get("entropy", 0)
                cv2.putText(display, f"entropy: {ent:.3f}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                cv2.imshow("Waste Classification - 按 q 退出", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self.stop()
        if total_count > 0:
            print(f"摄像头识别结束: 共 {total_count} 帧, "
                  f"未知垃圾 {unknown_count} 帧 ({unknown_count/total_count:.1%})")

    def stop(self):
        """释放摄像头"""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()


def demo_inference():
    """推理演示"""
    import argparse

    parser = argparse.ArgumentParser(description="垃圾分类推理")
    parser.add_argument("--model", type=str, default="mobilenet_v2", help="模型名称")
    parser.add_argument("--weights", type=str, default=None, help="模型权重路径")
    parser.add_argument("--image", type=str, help="图片路径")
    parser.add_argument("--camera", action="store_true", help="使用摄像头")
    parser.add_argument("--topk", type=int, default=1, help="显示 Top-K 结果")
    args = parser.parse_args()

    classifier = WasteClassifier(args.model, args.weights)

    if args.camera:
        cam = CameraClassifier(args.model, args.weights)
        cam.run_loop()
    elif args.image:
        if args.topk > 1:
            results, uncertainty = classifier.predict_topk(args.image, k=args.topk)
            print(f"\n图片: {args.image}")
            for i, (label, conf) in enumerate(results):
                print(f"  Top-{i+1}: {label} ({conf:.2%})")
            print(f"  不确定性 - 熵: {uncertainty['entropy']:.4f}, 概率差: {uncertainty['margin']:.4f}")
        else:
            label, conf = classifier.predict(args.image)
            print(f"\n图片: {args.image}")
            print(f"  预测: {label} ({conf:.2%})")
    else:
        print("请指定 --image 或 --camera 参数")


if __name__ == "__main__":
    demo_inference()
