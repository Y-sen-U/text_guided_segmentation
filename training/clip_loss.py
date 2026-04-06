import torch
import torch.nn as nn
import torch.nn.functional as F

class MedCLIPLoss(nn.Module):
    """
    MedCLIP 风格的图像-文本对比损失（InfoNCE 变体）
    用于对齐图像和文本特征的语义空间
    """
    def __init__(self, temperature=0.07):
        super(MedCLIPLoss, self).__init__()
        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss()
    
    def forward(self, image_embeds, text_embeds):
        """
        参数:
            image_embeds: [batch_size, embed_dim] - 图像特征嵌入
            text_embeds: [batch_size, embed_dim] - 文本特征嵌入
        
        返回:
            loss: 对比损失值
        """
        # 计算图像-文本相似度矩阵
        similarity_matrix = torch.matmul(image_embeds, text_embeds.T) / self.temperature
        
        # 构建真实标签（对角线元素为正样本）
        batch_size = image_embeds.shape[0]
        labels = torch.arange(batch_size, device=image_embeds.device)
        
        # 计算图像作为查询时的损失
        image_loss = self.cross_entropy(similarity_matrix, labels)
        
        # 计算文本作为查询时的损失
        text_loss = self.cross_entropy(similarity_matrix.T, labels)
        
        # 平均两个方向的损失
        loss = (image_loss + text_loss) / 2
        
        return loss