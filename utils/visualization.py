import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from PIL import Image
from torchvision import transforms

# 导入自定义模块
from models.fusion_module import TextGuidedUNet
from utils.preprocess import MedicalImageDataset

# 解析命令行参数
parser = argparse.ArgumentParser(description='Visualize Segmentation Results')
parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
parser.add_argument('--dataset', type=str, default='BUSI', help='数据集名称')
parser.add_argument('--num_samples', type=int, default=8, help='可视化样本数量')
parser.add_argument('--image_size', type=int, default=256, help='图像大小')
args = parser.parse_args()

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 数据集路径
data_root = './data'
dataset_path = os.path.join(data_root, args.dataset)
image_dir = os.path.join(dataset_path, 'images')
mask_dir = os.path.join(dataset_path, 'masks')
metadata_path = os.path.join(dataset_path, 'metadata.csv')

# 创建测试数据集
transform = transforms.Compose([
    transforms.Resize((args.image_size, args.image_size)),
    transforms.ToTensor()
])

dataset = MedicalImageDataset(
    image_dir=image_dir,
    mask_dir=mask_dir,
    metadata_path=metadata_path,
    dataset_name=args.dataset,
    transforms=lambda img, msk: (transform(img), transform(msk))
)

# 随机选择样本
indices = np.random.choice(len(dataset), size=args.num_samples, replace=False)

# 初始化模型
model = TextGuidedUNet(
    in_channels=3,
    out_channels=1,
    features=[64, 128, 256, 512],
    text_embed_dim=256
).to(device)

# 加载模型权重
model.load_state_dict(torch.load(args.checkpoint, map_location=device))
model.eval()

# 创建结果目录
results_dir = './results/visualizations'
os.makedirs(results_dir, exist_ok=True)

# 可视化函数
def visualize_results(images, masks, predictions, texts, indices, save_path=None):
    """
    可视化分割结果
    
    参数:
        images: 原始图像
        masks: 真实掩码
        predictions: 预测掩码
        texts: 文本提示
        indices: 样本索引
        save_path: 保存路径
    """
    num_samples = images.shape[0]
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5*num_samples))
    
    for i in range(num_samples):
        # 转换为 numpy 数组
        image = images[i].permute(1, 2, 0).cpu().numpy()
        mask = masks[i].squeeze().cpu().numpy()
        pred = predictions[i].squeeze().cpu().numpy()
        text = texts[i]
        idx = indices[i]
        
        # 原始图像
        axes[i, 0].imshow(image)
        axes[i, 0].set_title(f'Sample {idx}\n{text}', fontsize=8)
        axes[i, 0].axis('off')
        
        # 真实掩码
        axes[i, 1].imshow(image)
        axes[i, 1].imshow(mask, cmap='jet', alpha=0.5, norm=colors.Normalize(vmin=0, vmax=1))
        axes[i, 1].set_title('Ground Truth', fontsize=10)
        axes[i, 1].axis('off')
        
        # 预测掩码
        axes[i, 2].imshow(image)
        axes[i, 2].imshow(pred, cmap='jet', alpha=0.5, norm=colors.Normalize(vmin=0, vmax=1))
        axes[i, 2].set_title('Prediction', fontsize=10)
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()

# 处理样本
images_list = []
masks_list = []
predictions_list = []
texts_list = []

with torch.no_grad():
    for idx in indices:
        image, mask, text = dataset[idx]
        images_list.append(image)
        masks_list.append(mask)
        texts_list.append(text)
    
    # 批量处理
    images = torch.stack(images_list).to(device)
    masks = torch.stack(masks_list).to(device)
    
    # 前向传播
    logits, _, _ = model(images, texts_list)
    predictions = torch.sigmoid(logits) > 0.5

# 可视化结果
visualize_results(
    images, 
    masks, 
    predictions, 
    texts_list, 
    indices,
    save_path=os.path.join(results_dir, f'{args.dataset}_segmentation_results.png')
)