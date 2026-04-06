import torch
import torch.nn as nn
import torch.nn.functional as F
from models.unet import UNet
from models.text_encoder import MedCLIPTextEncoder

class CrossAttentionFusion(nn.Module):
    def __init__(self, text_dim, image_dim, num_heads=4):
        super(CrossAttentionFusion, self).__init__()
        self.text_dim = text_dim
        self.image_dim = image_dim
        self.num_heads = num_heads
        
        # 线性投影层
        self.W_q = nn.Linear(text_dim, image_dim)
        self.W_k = nn.Linear(image_dim, image_dim)
        self.W_v = nn.Linear(image_dim, image_dim)
        self.W_o = nn.Linear(image_dim, image_dim)
    
    def forward(self, text_embeds, image_features):
        batch_size, image_dim, H, W = image_features.shape
        image_features_flat = image_features.view(batch_size, image_dim, H*W).permute(0, 2, 1)
        
        q = self.W_q(text_embeds)
        k = self.W_k(image_features_flat)
        v = self.W_v(image_features_flat)
        
        attention_scores = torch.matmul(q.unsqueeze(1), k.transpose(-2, -1)) / torch.sqrt(torch.tensor(image_dim, dtype=torch.float32))
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        attended_values = torch.matmul(attention_weights, v).squeeze(1)
        fused_features = image_features_flat + attended_values.unsqueeze(1)
        
        return fused_features.permute(0, 2, 1).view(batch_size, image_dim, H, W)

class TextGuidedUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512], text_embed_dim=256, clip_pretrained_path=None):
        super(TextGuidedUNet, self).__init__()
        
        self.unet = UNet(in_channels, out_channels, features)
        self.text_encoder = MedCLIPTextEncoder(output_dim=text_embed_dim, pretrained_path=clip_pretrained_path)
        self.fusion_module = CrossAttentionFusion(text_embed_dim, features[-1]*2)
        self.image_projection = nn.Linear(features[-1]*2, text_embed_dim)
    
    def forward(self, images, texts):
        # 下采样（U-Net 编码器）
        skip_connections = []
        x = images
        for down in self.unet.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.unet.pool(x)
        
        # 瓶颈层特征
        bottleneck_features = self.unet.bottleneck(x)
        
        # 文本编码
        text_embeds = self.text_encoder(texts)
        
        # 融合
        fused_features = self.fusion_module(text_embeds, bottleneck_features)
        
        # 上采样（U-Net 解码器）
        x = fused_features
        skip_connections = skip_connections[::-1]
        
        for idx in range(0, len(self.unet.ups), 2):
            x = self.unet.ups[idx](x)
            skip_connection = skip_connections[idx//2]
            if x.shape != skip_connection.shape:
                x = F.interpolate(x, size=skip_connection.shape[2:], mode='bilinear', align_corners=True)
            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.unet.ups[idx+1](concat_skip)
        
        segmentation_logits = self.unet.final_conv(x)
        
        # 图像嵌入用于对比损失
        image_embeds = self.image_projection(bottleneck_features.mean(dim=(2, 3)))
        image_embeds = F.normalize(image_embeds, p=2, dim=1)
        
        return segmentation_logits, image_embeds, text_embeds