"""垃圾分类深度学习项目 —— 一键执行脚本"""
import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from config import RAW_DIR, PROCESSED_DIR, SPLITS_DIR, MODEL_DIR, TRASHNET_RAW_DIR


def main():
    parser = argparse.ArgumentParser(description="垃圾分类深度学习项目")
    parser.add_argument("--phase", type=str, default="all",
                        choices=["all", "a", "b", "c", "d", "infer", "app"],
                        help="执行哪个阶段 (all=全部, a=数据处理, b=训练, c=优化, d=推理, app=界面)")
    parser.add_argument("--data", type=str, default=None,
                        help="原始数据目录 (默认 data/raw/trashnet)")
    parser.add_argument("--model", type=str, default="mobilenet_v2",
                        help="分类模型名称")
    parser.add_argument("--epochs", type=int, default=50,
                        help="训练轮数")
    parser.add_argument("--image", type=str, default=None,
                        help="推理用的图片路径")
    parser.add_argument("--interface", type=str, default="gradio",
                        choices=["gradio", "streamlit"],
                        help="界面类型")
    args = parser.parse_args()

    print("=" * 60)
    print("  垃圾分类深度学习项目")
    print("=" * 60)
    print(f"  设备: {__import__('config').DEVICE}")
    print(f"  数据目录: {RAW_DIR}")
    print(f"  输出目录: {MODEL_DIR}")
    print("=" * 60)

    if args.phase in ("all", "a"):
        print("\n>>> 阶段A：数据预处理")
        from data_preprocessing import run_phase_a
        input_dir = args.data or TRASHNET_RAW_DIR or os.path.join(RAW_DIR, "trashnet")
        # 检查数据是否存在
        if not os.path.isdir(input_dir):
            print(f"\n[!] 数据目录不存在: {input_dir}")
            print("请先下载数据集放到 data/raw/trashnet/ 或 trashnet-master/ 目录下")
            print("  git clone https://github.com/garythung/trashnet.git")
        else:
            run_phase_a(input_dir)

    if args.phase in ("all", "b"):
        print("\n>>> 阶段B：模型训练")
        from train_classifier import run_phase_b
        run_phase_b(SPLITS_DIR, epochs=args.epochs, model=args.model)

    if args.phase in ("all", "c"):
        print("\n>>> 阶段C：模型优化")
        from optimize import run_phase_c
        run_phase_c(SPLITS_DIR)

    if args.phase in ("all", "d"):
        print("\n>>> 阶段D：模型导出")
        from optimize import export_model
        model_path = os.path.join(MODEL_DIR, f"{args.model}_best.pth")
        if os.path.exists(model_path):
            export_model(args.model, model_path)
        else:
            print(f"[!] 模型文件不存在: {model_path}，请先执行训练")

    if args.phase == "infer":
        print("\n>>> 推理模式")
        from inference import WasteClassifier
        classifier = WasteClassifier(args.model)
        if args.image:
            label, conf = classifier.predict(args.image)
            print(f"\n图片: {args.image}")
            print(f"预测: {label} ({conf:.2%})")
        else:
            print("请使用 --image 指定图片路径")

    if args.phase == "app":
        print("\n>>> 启动 Web 界面")
        from app import run_app
        run_app(interface=args.interface, model_name=args.model)


if __name__ == "__main__":
    main()
