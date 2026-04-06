import os
import sys
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from datetime import datetime
import logging

def setup_file_logger(log_dir, dataset_name):
    """设置文件日志记录器"""
    os.makedirs(log_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, f'training_{dataset_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    
    logger = logging.getLogger('training_logger')
    logger.setLevel(logging.INFO)
    
    # 清除已有的 handlers
    logger.handlers.clear()
    
    # 文件 handler
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_formatter)
    
    # 控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger, log_file

def get_model_size(model):
    """计算模型大小（MB）"""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb

def count_parameters(model, trainable_only=False):
    """计算模型参数数量"""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())

def print_model_info(model, model_name="Model"):
    """打印模型详细信息"""
    total_params = count_parameters(model)
    trainable_params = count_parameters(model, trainable_only=True)
    frozen_params = total_params - trainable_params
    model_size = get_model_size(model)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"{model_name} 信息:")
    logger.info(f"{'='*60}")
    logger.info(f"  模型大小: {model_size:.2f} MB")
    logger.info(f"  总参数数量: {total_params:,}")
    logger.info(f"  可训练参数: {trainable_params:,}")
    logger.info(f"  冻结参数: {frozen_params:,}")
    logger.info(f"  参数冻结率: {frozen_params/total_params*100:.1f}%")
    
    logger.info(f"\n  子模块信息:")
    for name, module in model.named_children():
        module_params = count_parameters(module)
        module_trainable = count_parameters(module, trainable_only=True)
        logger.info(f"    - {name}: {module_params:,} 参数 (可训练: {module_trainable:,})")
    logger.info(f"{'='*60}")

# 导入自定义模块
from models.fusion_module import TextGuidedUNet
from training.semi_supervised import SemiSupervisedTrainer
from training.clip_loss import MedCLIPLoss
from utils.preprocess import create_data_loaders, create_combined_data_loaders
from evaluation.metrics import SegmentationMetrics

# 解析命令行参数
parser = argparse.ArgumentParser(description='Text-Guided Semi-Supervised Medical Image Segmentation')
parser.add_argument('--config', type=str, default='config.py', help='配置文件路径')
parser.add_argument('--dataset', type=str, default=None, help='数据集名称（单数据集模式）')
parser.add_argument('--datasets', type=str, default=None, help='合并数据集列表，用逗号分隔，如: BUSI,ISIC2018,Kvasir-SEG')
parser.add_argument('--labeled_ratio', type=float, default=0.2, help='有标签样本比例')
parser.add_argument('--ablation', type=str, default='full', help='消融实验类型')
args = parser.parse_args()

# 加载配置文件
exec(open(args.config).read())

# 确定使用的数据集模式（在加载 config 之后，因为需要 log_dir）
if args.datasets:
    dataset_list = [d.strip() for d in args.datasets.split(',')]
    train_mode = 'combined'
    active_dataset_name = '_'.join(dataset_list)
elif args.dataset:
    dataset_list = [args.dataset]
    train_mode = 'single'
    active_dataset_name = args.dataset
else:
    raise ValueError("必须指定 --dataset 或 --datasets 参数")

# 设置设备
device = torch.device(device)

# 设置文件日志
logger, log_file = setup_file_logger(log_dir, active_dataset_name)

logger.info(f"日志文件保存位置: {log_file}")
logger.info(f"使用{'合并数据集' if train_mode == 'combined' else '单数据集'}模式: {dataset_list}")

# 打印训练开始信息
logger.info(f"{'='*60}")
logger.info(f"训练开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
logger.info(f"{'='*60}")
logger.info(f"配置信息:")
logger.info(f"  训练模式: {'合并数据集' if train_mode == 'combined' else '单数据集'}")
logger.info(f"  数据集: {active_dataset_name}")
logger.info(f"  有标签样本比例: {labeled_ratio}")
logger.info(f"  批次大小: {batch_size}")
logger.info(f"  训练轮数: {epochs}")
logger.info(f"  学习率: {lr}")
logger.info(f"  设备: {device}")
logger.info(f"  半监督权重: {consistency_weight}")
logger.info(f"  CLIP权重: {clip_weight}")
logger.info(f"  伪标签阈值: {pseudo_threshold}")
logger.info(f"  消融实验: {args.ablation}")
logger.info(f"{'='*60}")

# 创建数据加载器
if train_mode == 'combined':
    logger.info(f"Loading combined datasets: {dataset_list}...")
    labeled_loader, unlabeled_loader, val_loader = create_combined_data_loaders(
        data_root=data_root,
        datasets=dataset_list,
        labeled_ratio=labeled_ratio,
        batch_size=batch_size,
        image_size=image_size
    )
else:
    logger.info(f"Loading {args.dataset} dataset...")
    labeled_loader, unlabeled_loader, val_loader = create_data_loaders(
        data_root=data_root,
        dataset_name=args.dataset,
        labeled_ratio=labeled_ratio,
        batch_size=batch_size,
        image_size=image_size
    )

# 初始化模型
logger.info("Initializing model...")
model = TextGuidedUNet(
    in_channels=3,
    out_channels=1,
    features=[64, 128, 256, 512],
    text_embed_dim=text_embed_dim,
    clip_pretrained_path='models/pretrained/clip/ViT-B-32.pt'
).to(device)

# 打印模型详细信息
print_model_info(model, "TextGuidedUNet")

# 初始化损失函数
criterion = nn.BCEWithLogitsLoss()
clip_loss = MedCLIPLoss(temperature=0.07)
clip_loss.clip_weight = clip_weight  # 设置对比损失权重

# 初始化优化器
optimizer = optim.Adam(model.parameters(), lr=lr)

# 初始化半监督训练器
trainer = SemiSupervisedTrainer(
    model=model,
    optimizer=optimizer,
    criterion=criterion,
    clip_loss=clip_loss,
    consistency_weight=consistency_weight,
    pseudo_threshold=pseudo_threshold
)

# 初始化评估指标
metrics = SegmentationMetrics(threshold=0.5)

# 创建 TensorBoard 日志记录器
writer = SummaryWriter(log_dir=log_dir)

# 创建检查点目录
os.makedirs(checkpoint_dir, exist_ok=True)

# 开始训练
logger.info("Starting training...")
best_dice = 0.0
training_start_time = time.time()

for epoch in range(epochs):
    epoch_start_time = time.time()
    model.train()
    total_loss = 0.0
    total_supervised_loss = 0.0
    total_consistency_loss = 0.0
    total_clip_loss = 0.0
    
    # 为无标签数据创建迭代器（如果有的话）
    if len(unlabeled_loader) > 0:
        unlabeled_iter = iter(unlabeled_loader)
    else:
        unlabeled_iter = None
    
    # 创建进度条
    pbar = tqdm(enumerate(labeled_loader), total=len(labeled_loader), desc=f"Epoch {epoch+1}/{epochs}")
    
    for batch_idx, labeled_batch in pbar:
        # 将数据移到设备上
        labeled_images, masks, labeled_texts = labeled_batch
        labeled_images = labeled_images.to(device)
        masks = masks.to(device)
        
        # 处理无标签数据（如果有的话）
        if unlabeled_iter is not None:
            try:
                unlabeled_batch = next(unlabeled_iter)
                weak_augmented_images, strong_augmented_images, unlabeled_texts = unlabeled_batch
                weak_augmented_images = weak_augmented_images.to(device)
                strong_augmented_images = strong_augmented_images.to(device)
            except StopIteration:
                # 无标签数据用完了，重新创建迭代器
                unlabeled_iter = iter(unlabeled_loader)
                weak_augmented_images = labeled_images
                strong_augmented_images = labeled_images
                unlabeled_texts = labeled_texts
        else:
            # 没有无标签数据
            weak_augmented_images = labeled_images
            strong_augmented_images = labeled_images
            unlabeled_texts = labeled_texts
        
        # 处理文本批次
        # 确保文本批次与图像批次大小匹配
        if len(labeled_texts) != labeled_images.shape[0]:
            labeled_texts = labeled_texts[:labeled_images.shape[0]]
        if len(unlabeled_texts) != weak_augmented_images.shape[0]:
            unlabeled_texts = unlabeled_texts[:weak_augmented_images.shape[0]]
        
        # 训练步骤
        loss, supervised_loss, consistency_loss, clip_loss_value = trainer.train_step(
            labeled_batch=(labeled_images, masks, labeled_texts),
            unlabeled_batch=(weak_augmented_images, strong_augmented_images, unlabeled_texts)
        )
        
        # 累积损失
        total_loss += loss
        total_supervised_loss += supervised_loss
        total_consistency_loss += consistency_loss
        total_clip_loss += clip_loss_value
        
        # 更新进度条
        pbar.set_postfix({
            'loss': loss,
            'supervised_loss': supervised_loss,
            'consistency_loss': consistency_loss,
            'clip_loss': clip_loss_value
        })
    
    # 计算平均损失
    avg_loss = total_loss / len(labeled_loader)
    avg_supervised_loss = total_supervised_loss / len(labeled_loader)
    avg_consistency_loss = total_consistency_loss / len(labeled_loader)
    avg_clip_loss = total_clip_loss / len(labeled_loader)
    
    # 记录损失到 TensorBoard
    writer.add_scalar('Loss/total', avg_loss, epoch)
    writer.add_scalar('Loss/supervised', avg_supervised_loss, epoch)
    writer.add_scalar('Loss/consistency', avg_consistency_loss, epoch)
    writer.add_scalar('Loss/clip', avg_clip_loss, epoch)
    
    # 评估模型
    logger.info("Evaluating model...")
    model.eval()
    total_metrics = {
        'dice': 0.0,
        'iou': 0.0,
        'precision': 0.0,
        'recall': 0.0,
        'accuracy': 0.0
    }
    
    with torch.no_grad():
        for batch in val_loader:
            images, masks, texts = batch
            images = images.to(device)
            masks = masks.to(device)
            
            # 确保文本批次与图像批次大小匹配
            if len(texts) != images.shape[0]:
                texts = texts[:images.shape[0]]
            
            # 前向传播
            logits, _, _ = model(images, texts)
            
            # 计算指标
            batch_metrics = metrics.compute_all(logits, masks)
            
            # 累积指标
            for key in total_metrics:
                total_metrics[key] += batch_metrics[key]
    
    # 计算平均指标
    for key in total_metrics:
        total_metrics[key] /= len(val_loader)
    
    # 记录指标到 TensorBoard
    for key, value in total_metrics.items():
        writer.add_scalar(f'Metrics/{key}', value, epoch)
    
    # 计算 epoch 时间
    epoch_time = time.time() - epoch_start_time
    total_training_time = time.time() - training_start_time
    
    # 打印评估结果
    logger.info(f"\nEpoch {epoch+1}/{epochs} 完成 (耗时: {epoch_time:.2f}秒)")
    logger.info(f"  损失信息:")
    logger.info(f"    - 总损失: {avg_loss:.4f}")
    logger.info(f"    - 监督损失: {avg_supervised_loss:.4f}")
    logger.info(f"    - 一致性损失: {avg_consistency_loss:.4f}")
    logger.info(f"    - CLIP对比损失: {avg_clip_loss:.4f}")
    logger.info(f"  评估指标:")
    for key, value in total_metrics.items():
        logger.info(f"    - {key}: {value:.4f}")
    logger.info(f"  累计训练时间: {total_training_time/60:.2f}分钟")
    
    # 保存最佳模型
    if total_metrics['dice'] > best_dice:
        best_dice = total_metrics['dice']
        torch.save(model.state_dict(), os.path.join(checkpoint_dir, f'best_model_{active_dataset_name}.pth'))
        logger.info(f"  [保存] 最佳模型更新 (Dice: {best_dice:.4f})")
    
    # 定期保存模型
    if (epoch + 1) % save_interval == 0:
        torch.save(model.state_dict(), os.path.join(checkpoint_dir, f'model_epoch_{epoch+1}.pth'))
        logger.info(f"  [保存] 定期保存 (epoch {epoch+1})")

# 关闭 TensorBoard 日志记录器
writer.close()

# 打印训练完成总结
total_time = time.time() - training_start_time
logger.info(f"\n{'='*60}")
logger.info(f"训练完成!")
logger.info(f"{'='*60}")
logger.info(f"  完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
logger.info(f"  总训练时间: {total_time/60:.2f}分钟 ({total_time/3600:.2f}小时)")
logger.info(f"  训练轮数: {epochs}")
logger.info(f"  最佳 Dice: {best_dice:.4f}")
logger.info(f"  模型保存位置: {checkpoint_dir}")
logger.info(f"  日志保存位置: {log_file}")
logger.info(f"{'='*60}")