import torch
import torch.nn as nn
import torch.nn.functional as F

class SemiSupervisedTrainer:
    """
    基于 FixMatch 风格的半监督学习训练器
    包含伪标签生成与一致性正则化
    """
    def __init__(self, model, optimizer, criterion, clip_loss, consistency_weight=0.5, pseudo_threshold=0.8, temperature=0.07):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion  # 分割损失函数（如 BCEWithLogitsLoss 或 DiceLoss）
        self.clip_loss = clip_loss  # 图像-文本对比损失
        self.consistency_weight = consistency_weight  # 伪标签损失权重
        self.pseudo_threshold = pseudo_threshold  # 伪标签置信度阈值
    
    def generate_pseudo_labels(self, weak_augmented_images, texts):
        """
        生成伪标签
        
        参数:
            weak_augmented_images: 弱增强的无标签图像
            texts: 对应的文本提示
        
        返回:
            pseudo_masks: 生成的伪标签掩码
            mask_confidence: 伪标签置信度
        """
        with torch.no_grad():
            # 生成伪标签
            logits, _, _ = self.model(weak_augmented_images, texts)
            probs = torch.sigmoid(logits)
            
            # 计算置信度
            mask_confidence = torch.max(probs, dim=1, keepdim=True)[0]
            
            # 应用阈值过滤低置信度预测
            pseudo_masks = (probs >= self.pseudo_threshold).float()
        
        return pseudo_masks, mask_confidence
    
    def train_step(self, labeled_batch, unlabeled_batch):
        """
        单步训练
        
        参数:
            labeled_batch: 有标签数据批次，包含 (images, masks, texts)
            unlabeled_batch: 无标签数据批次，包含 (weak_augmented_images, strong_augmented_images, texts)
        
        返回:
            loss: 总损失
            supervised_loss: 有监督损失
            consistency_loss: 一致性损失
            clip_loss_value: 对比损失
        """
        # 处理有标签数据
        labeled_images, masks, labeled_texts = labeled_batch
        
        # 前向传播
        logits_labeled, image_embeds_labeled, text_embeds_labeled = self.model(labeled_images, labeled_texts)
        
        # 计算有监督分割损失
        supervised_loss = self.criterion(logits_labeled, masks)
        
        # 计算图像-文本对比损失
        clip_loss_value = self.clip_loss(image_embeds_labeled, text_embeds_labeled)
        
        # 处理无标签数据
        weak_augmented_images, strong_augmented_images, unlabeled_texts = unlabeled_batch
        
        # 生成伪标签
        pseudo_masks, mask_confidence = self.generate_pseudo_labels(weak_augmented_images, unlabeled_texts)
        
        # 使用强增强图像进行预测
        logits_strong, _, _ = self.model(strong_augmented_images, unlabeled_texts)
        
        # 计算一致性损失（仅对高置信度伪标签应用）
        consistency_loss = self.criterion(logits_strong, pseudo_masks) * mask_confidence
        consistency_loss = consistency_loss.mean()
        
        # 总损失
        loss = supervised_loss + self.consistency_weight * consistency_loss + self.clip_loss.clip_weight * clip_loss_value
        
        # 反向传播和优化
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item(), supervised_loss.item(), consistency_loss.item(), clip_loss_value.item()
    
    def evaluate(self, test_loader, device):
        """
        模型评估
        
        参数:
            test_loader: 测试数据加载器
            device: 计算设备
        
        返回:
            metrics: 评估指标字典
        """
        self.model.eval()
        total_loss = 0.0
        total_dice = 0.0
        
        with torch.no_grad():
            for batch in test_loader:
                images, masks, texts = batch
                images = images.to(device)
                masks = masks.to(device)
                
                # 前向传播
                logits, _, _ = self.model(images, texts)
                
                # 计算损失
                loss = self.criterion(logits, masks)
                total_loss += loss.item()
                
                # 计算 Dice 系数
                preds = torch.sigmoid(logits) > 0.5
                dice = self._calculate_dice(preds, masks)
                total_dice += dice.item()
        
        # 计算平均指标
        avg_loss = total_loss / len(test_loader)
        avg_dice = total_dice / len(test_loader)
        
        metrics = {
            'loss': avg_loss,
            'dice': avg_dice
        }
        
        return metrics
    
    def _calculate_dice(self, preds, targets):
        """
        计算 Dice 系数
        
        参数:
            preds: 预测掩码
            targets: 真实掩码
        
        返回:
            dice: Dice 系数
        """
        smooth = 1e-5
        preds = preds.float()
        targets = targets.float()
        
        intersection = (preds * targets).sum(dim=(2, 3))
        union = preds.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        
        dice = (2.0 * intersection + smooth) / (union + smooth)
        
        return dice.mean()