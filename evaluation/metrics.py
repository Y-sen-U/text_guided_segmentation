import torch
import numpy as np
from sklearn.metrics import precision_score, recall_score, accuracy_score

class SegmentationMetrics:
    """
    医学图像分割评估指标
    包含 Dice 系数、IoU、Precision、Recall 和 Accuracy
    """
    def __init__(self, threshold=0.5):
        self.threshold = threshold
    
    def dice_coefficient(self, preds, targets):
        """
        计算 Dice 系数
        
        参数:
            preds: 预测的 logits 或概率图
            targets: 真实掩码
        
        返回:
            dice: Dice 系数
        """
        smooth = 1e-5
        
        # 如果输入是 logits，转换为概率
        if preds.dim() == 4:
            preds = torch.sigmoid(preds)
        
        # 阈值化
        preds = (preds > self.threshold).float()
        targets = targets.float()
        
        # 计算交并集
        intersection = (preds * targets).sum(dim=(2, 3))
        union = preds.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        
        # 计算 Dice 系数
        dice = (2.0 * intersection + smooth) / (union + smooth)
        
        return dice.mean().item()
    
    def iou(self, preds, targets):
        """
        计算 IoU（Jaccard 指数）
        
        参数:
            preds: 预测的 logits 或概率图
            targets: 真实掩码
        
        返回:
            iou: IoU 指数
        """
        smooth = 1e-5
        
        # 如果输入是 logits，转换为概率
        if preds.dim() == 4:
            preds = torch.sigmoid(preds)
        
        # 阈值化
        preds = (preds > self.threshold).float()
        targets = targets.float()
        
        # 计算交并集
        intersection = (preds * targets).sum(dim=(2, 3))
        union = (preds + targets).sum(dim=(2, 3)) - intersection
        
        # 计算 IoU
        iou = (intersection + smooth) / (union + smooth)
        
        return iou.mean().item()
    
    def precision(self, preds, targets):
        """
        计算 Precision
        
        参数:
            preds: 预测的 logits 或概率图
            targets: 真实掩码
        
        返回:
            precision: Precision 值
        """
        # 如果输入是 logits，转换为概率
        if preds.dim() == 4:
            preds = torch.sigmoid(preds)
        
        # 阈值化预测
        preds = (preds > self.threshold).float()
        
        # 二值化 targets（如果是连续值）
        targets = targets.float()
        unique_vals = targets.unique()
        # 检查是否已经是二值的（只有0和1两个值，或者只有0或只有1）
        if len(unique_vals) > 2 or (len(unique_vals) == 2 and (unique_vals.max() > 1 or unique_vals.min() < 0)):
            targets = (targets > 0.5).float()
        
        # 展平为一维数组
        preds = preds.view(-1).cpu().numpy()
        targets = targets.view(-1).cpu().numpy()
        
        # 计算 Precision
        precision = precision_score(targets, preds, zero_division=0)
        
        return precision
    
    def recall(self, preds, targets):
        """
        计算 Recall
        
        参数:
            preds: 预测的 logits 或概率图
            targets: 真实掩码
        
        返回:
            recall: Recall 值
        """
        # 如果输入是 logits，转换为概率
        if preds.dim() == 4:
            preds = torch.sigmoid(preds)
        
        # 阈值化预测
        preds = (preds > self.threshold).float()
        
        # 二值化 targets（如果是连续值）
        targets = targets.float()
        unique_vals = targets.unique()
        # 检查是否已经是二值的（只有0和1两个值，或者只有0或只有1）
        if len(unique_vals) > 2 or (len(unique_vals) == 2 and (unique_vals.max() > 1 or unique_vals.min() < 0)):
            targets = (targets > 0.5).float()
        
        # 展平为一维数组
        preds = preds.view(-1).cpu().numpy()
        targets = targets.view(-1).cpu().numpy()
        
        # 计算 Recall
        recall = recall_score(targets, preds, zero_division=0)
        
        return recall
    
    def accuracy(self, preds, targets):
        """
        计算 Accuracy
        
        参数:
            preds: 预测的 logits 或概率图
            targets: 真实掩码
        
        返回:
            accuracy: Accuracy 值
        """
        # 如果输入是 logits，转换为概率
        if preds.dim() == 4:
            preds = torch.sigmoid(preds)
        
        # 阈值化预测
        preds = (preds > self.threshold).float()
        
        # 二值化 targets（如果是连续值）
        targets = targets.float()
        unique_vals = targets.unique()
        # 检查是否已经是二值的（只有0和1两个值，或者只有0或只有1）
        if len(unique_vals) > 2 or (len(unique_vals) == 2 and (unique_vals.max() > 1 or unique_vals.min() < 0)):
            targets = (targets > 0.5).float()
        
        # 展平为一维数组
        preds = preds.view(-1).cpu().numpy()
        targets = targets.view(-1).cpu().numpy()
        
        # 计算 Accuracy
        accuracy = accuracy_score(targets, preds)
        
        return accuracy
    
    def compute_all(self, preds, targets):
        """
        计算所有指标
        
        参数:
            preds: 预测的 logits 或概率图
            targets: 真实掩码
        
        返回:
            metrics: 包含所有指标的字典
        """
        metrics = {
            'dice': self.dice_coefficient(preds, targets),
            'iou': self.iou(preds, targets),
            'precision': self.precision(preds, targets),
            'recall': self.recall(preds, targets),
            'accuracy': self.accuracy(preds, targets)
        }
        
        return metrics