"""阶段D：推理接口封装 —— 输入图片 → 输出类别 + 置信度"""
import os
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DEVICE, NUM_CLASSES, CLASS_NAMES, IMG_SIZE, MODEL_DIR
from train_classifier import build_classifier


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
            self.model.load_state_dict(state_dict, strict=False)
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def predict(self, image):
        """单张图片推理

        Args:
            image: 文件路径 (str) 或 numpy array (H, W, 3) BGR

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
        """Top-K 预测"""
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

        return results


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

    def run_frame(self):
        """处理一帧"""
        if self.cap is None:
            raise RuntimeError("请先调用 start()")

        ret, frame = self.cap.read()
        if not ret:
            return None, None, None

        label, conf = self.classifier.predict(frame)
        return frame, label, conf

    def run_loop(self):
        """摄像头实时推理循环"""
        self.start()

        while True:
            frame, label, conf = self.run_frame()

            if frame is not None:
                # 绘制结果
                display = frame.copy()
                text = f"{label}: {conf:.2%}"
                cv2.putText(display, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 255, 0), 2)
                cv2.imshow("Waste Classification", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self.stop()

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
            results = classifier.predict_topk(args.image, k=args.topk)
            print(f"\n图片: {args.image}")
            for i, (label, conf) in enumerate(results):
                print(f"  Top-{i+1}: {label} ({conf:.2%})")
        else:
            label, conf = classifier.predict(args.image)
            print(f"\n图片: {args.image}")
            print(f"  预测: {label} ({conf:.2%})")
    else:
        print("请指定 --image 或 --camera 参数")


if __name__ == "__main__":
    demo_inference()
