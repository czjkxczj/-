import torch
import ultralytics
import cv2

print(f'  PyTorch 版本: {torch.__version__}')
print(f'  CUDA 可用: {torch.cuda.is_available()}')
print(f'  Ultralytics: {ultralytics.__version__}')
print(f'  OpenCV: {cv2.__version__}')
print()
print('  环境配置完成！')
