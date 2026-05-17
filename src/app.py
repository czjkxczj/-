"""阶段D：Gradio 交互界面 —— 上传图片 → 显示分类结果"""
import os
import sys
import time
import numpy as np
import cv2
import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CLASS_NAMES, MODEL_DIR, IMG_SIZE
from inference import WasteClassifier


def create_app(model_name="mobilenet_v2", model_path=None):
    """创建 Gradio 应用"""

    # 初始化分类器
    classifier = WasteClassifier(model_name, model_path)
    print(f"已加载模型: {model_name}")

    # 历史记录
    history = []

    def classify_image(image):
        """处理上传的图片"""
        if image is None:
            return None, "请上传一张图片"

        start = time.time()
        label, confidence = classifier.predict(image)
        topk = classifier.predict_topk(image, k=3)
        elapsed = (time.time() - start) * 1000  # ms

        # 格式化结果文本
        result_text = f"### 分类结果\n\n"
        result_text += f"**{label.upper()}** — {confidence:.2%}\n\n"
        result_text += f"推理耗时: {elapsed:.1f} ms\n\n"
        result_text += "---\n\n"
        result_text += "#### Top-3 预测:\n\n"
        for i, (cls, conf) in enumerate(topk):
            bar = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
            result_text += f"{i+1}. **{cls}**: {bar} {conf:.2%}\n"

        # 更新历史
        history.append((label, confidence, elapsed))
        if len(history) > 50:
            history.pop(0)

        return image, result_text

    def get_history_text():
        if not history:
            return "暂无历史记录"
        text = "| # | 预测 | 置信度 | 耗时 |\n"
        text += "|---|------|--------|------|\n"
        for i, (label, conf, elapsed) in enumerate(reversed(history[-20:])):
            text += f"| {i+1} | {label} | {conf:.2%} | {elapsed:.1f}ms |\n"
        return text

    # 构建界面
    with gr.Blocks(title="垃圾分类识别系统") as app:
        gr.Markdown("""
        # ♻️ 垃圾分类识别系统

        基于深度学习的垃圾分类识别 —— 上传图片即可自动识别垃圾类别
        """)

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(label="上传图片", type="numpy")

                gr.Examples(
                    examples=[],
                    inputs=input_image,
                    label="示例图片",
                )

                submit_btn = gr.Button("开始识别", variant="primary", size="lg")

            with gr.Column(scale=1):
                output_image = gr.Image(label="已上传", type="numpy")
                output_text = gr.Markdown(label="识别结果", value="等待上传图片...")

        submit_btn.click(
            fn=classify_image,
            inputs=[input_image],
            outputs=[output_image, output_text],
        )

        with gr.Accordion("📊 识别历史", open=False):
            history_btn = gr.Button("刷新历史")
            history_text = gr.Markdown(value="暂无历史记录")
            history_btn.click(fn=get_history_text, outputs=[history_text])

        gr.Markdown("""
        ---
        ### 支持识别的垃圾类别

        | 类别 | 英文名 | 图标 |
        |------|--------|------|
        | 玻璃 | Glass | 🍾 |
        | 纸张 | Paper | 📄 |
        | 纸板 | Cardboard | 📦 |
        | 塑料 | Plastic | 🧴 |
        | 金属 | Metal | 🥫 |
        | 其他垃圾 | Trash | 🗑️ |

        ### 技术栈
        - **模型**: MobileNetV2 / ResNet18 (PyTorch)
        - **界面**: Gradio
        - **推理**: CPU / GPU 实时推理
        """)

    return app


def create_streamlit_app():
    """创建 Streamlit 界面（备选方案）"""
    try:
        import streamlit as st
    except ImportError:
        print("请安装 streamlit: pip install streamlit")
        return

    st.set_page_config(page_title="垃圾分类识别", page_icon="♻️", layout="wide")

    st.title("♻️ 垃圾分类识别系统")
    st.markdown("上传垃圾图片，AI 自动识别类别")

    # 加载模型
    @st.cache_resource
    def load_model():
        return WasteClassifier("mobilenet_v2")

    classifier = load_model()

    col1, col2 = st.columns(2)

    with col1:
        uploaded_file = st.file_uploader("选择图片", type=["jpg", "jpeg", "png", "bmp"])
        use_camera = st.checkbox("使用摄像头拍照")

        if use_camera:
            camera_image = st.camera_input("拍照")
            if camera_image:
                uploaded_file = camera_image

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        with col1:
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="上传的图片", use_column_width=True)

        with col2:
            with st.spinner("识别中..."):
                start = time.time()
                label, confidence = classifier.predict(image)
                elapsed = (time.time() - start) * 1000

                st.success(f"## {label.upper()}")
                st.metric("置信度", f"{confidence:.2%}")

                topk = classifier.predict_topk(image, k=3)
                st.write("### Top-3 预测")
                for i, (cls, conf) in enumerate(topk):
                    st.progress(conf, text=f"{cls}: {conf:.2%}")

                st.caption(f"推理耗时: {elapsed:.1f} ms")


def run_app(interface="gradio", **kwargs):
    """启动界面

    Args:
        interface: "gradio" | "streamlit"
    """
    if interface == "streamlit":
        # streamlit run app.py
        create_streamlit_app()
    else:
        app = create_app(**kwargs)
        app.launch(server_name="0.0.0.0", server_port=7860, share=False, theme=gr.themes.Soft())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--interface", type=str, default="gradio", choices=["gradio", "streamlit"])
    parser.add_argument("--model", type=str, default="mobilenet_v2")
    parser.add_argument("--weights", type=str, default=None)
    args = parser.parse_args()

    run_app(interface=args.interface, model_name=args.model, model_path=args.weights)
