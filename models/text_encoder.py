import torch
import torch.nn as nn
import pandas as pd
import os

class MedCLIPTextEncoder(nn.Module):
    def __init__(self, output_dim=256, pretrained_path=None):
        super(MedCLIPTextEncoder, self).__init__()
        self.output_dim = output_dim
        
        # 尝试加载本地 CLIP 模型
        local_clip_path = 'clip-vit-base-patch32-tokenizer'
        if os.path.exists(local_clip_path):
            print(f"Loading CLIP text encoder from local path: {local_clip_path}")
            try:
                from transformers import CLIPTextModel, CLIPTokenizer
                
                # 直接从本地路径加载完整的 CLIP 模型
                self.text_model = CLIPTextModel.from_pretrained(local_clip_path)
                self.tokenizer = CLIPTokenizer.from_pretrained(local_clip_path)
                self.text_model.eval()
                
                self.bert_dim = self.text_model.config.hidden_size
                print(f"Successfully loaded local CLIP text encoder, hidden size: {self.bert_dim}")
                
                self.use_local_clip = True
                
            except Exception as e:
                print(f"Failed to load local CLIP model: {e}")
                import traceback
                traceback.print_exc()
                self._use_fallback_clip()
        else:
            self._use_fallback_clip()
        
        # 线性投影层将文本特征映射到指定维度
        self.projection = nn.Linear(self.bert_dim, output_dim)
    
    def _use_fallback_clip(self):
        """使用 transformers 的 CLIP（需要网络或缓存）"""
        print("Warning: Using transformers CLIP (may require network or cached model)")
        from transformers import CLIPTextModel, CLIPTokenizer
        self.text_model = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        self.bert_dim = self.text_model.config.hidden_size
        self.use_local_clip = False
    
    def forward(self, texts):
        # 使用 transformers CLIP 进行推理
        inputs = self.tokenizer(
            texts, 
            padding=True, 
            truncation=True, 
            return_tensors="pt",
            max_length=77
        )
        
        # 将输入移到与模型相同的设备
        device = next(self.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # 获取文本模型输出
        with torch.no_grad():
            outputs = self.text_model(**inputs)
        
        # 使用 [CLS] 标记的输出作为文本表示
        text_embeds = outputs.last_hidden_state[:, 0, :]
        
        # 投影到指定维度
        text_embeds = self.projection(text_embeds)
        
        # L2 归一化
        text_embeds = torch.nn.functional.normalize(text_embeds, p=2, dim=1)
        
        return text_embeds

def get_prompt_from_metadata(metadata_path, dataset_name):
    """
    根据数据集的元数据生成文本提示
    """
    df = pd.read_csv(metadata_path)
    prompts = {}
    
    if dataset_name == 'BUSI':
        for idx, row in df.iterrows():
            filename = row['filename']
            label = row['label']
            if label == 'benign':
                prompt = "A benign breast tumor in ultrasound image"
            elif label == 'malignant':
                prompt = "A malignant breast tumor in ultrasound image"
            else:
                prompt = "A normal breast in ultrasound image"
            prompts[filename] = prompt
    
    elif dataset_name == 'ISIC2018':
        for idx, row in df.iterrows():
            filename = row['filename']
            label = row['label']
            prompt = f"Skin lesion segmentation of {label}"
            prompts[filename] = prompt
    
    elif dataset_name == 'Kvasir-SEG':
        for idx, row in df.iterrows():
            filename = row['filename']
            prompt = "Colorectal polyp segmentation in colonoscopy image"
            prompts[filename] = prompt
    
    return prompts