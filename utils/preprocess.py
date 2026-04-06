import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np

class CombinedDataset(Dataset):
    """
    合并数据集：支持多个医学图像分割数据集联合训练
    
    数据划分：先混合所有数据集，再按比例划分训练/验证
    """
    
    # 数据集配置：名称 -> (图像目录, 掩码目录, 文本提示)
    DATASET_CONFIGS = {
        'BUSI': {
            'image_dir': 'BUSI/images',
            'mask_dir': 'BUSI/masks',
            'metadata': 'BUSI/metadata.csv',
            'prompt_generator': lambda row: {
                'benign': "A benign breast tumor in ultrasound image",
                'malignant': "A malignant breast tumor in ultrasound image",
                'normal': "A normal breast in ultrasound image"
            }.get(row.get('label', ''), "Breast ultrasound image"),
            'mask_suffix': '_mask'
        },
        'ISIC2018': {
            'image_dir': 'ISIC2018/images',
            'mask_dir': 'ISIC2018/masks', 
            'metadata': 'ISIC2018/metadata.csv',
            'prompt_generator': lambda row: f"Skin lesion segmentation: {row.get('label', 'lesion')}",
            'mask_suffix': '_segmentation'
        },
        'Kvasir-SEG': {
            'image_dir': 'Kvasir-SEG/images',
            'mask_dir': 'Kvasir-SEG/masks',
            'metadata': None,  # 无 metadata，使用默认提示
            'prompt_generator': lambda row: "Colorectal polyp segmentation in colonoscopy image",
            'mask_suffix': ''  # 掩码与图像同名
        }
    }
    
    def __init__(self, data_root, datasets=None, split='train', train_ratio=0.8, 
                 transforms=None, labeled_ratio=0.2, image_size=256):
        """
        初始化合并数据集
        
        参数:
            data_root: 数据根目录
            datasets: 要合并的数据集列表，如 ['BUSI', 'ISIC2018', 'Kvasir-SEG']
            split: 'train' 或 'val'
            train_ratio: 训练集比例，默认 0.8
            transforms: 数据变换
            labeled_ratio: 有标签样本比例（仅训练集）
            image_size: 图像大小
        """
        self.data_root = data_root
        self.split = split
        self.train_ratio = train_ratio
        self.transforms = transforms
        self.labeled_ratio = labeled_ratio
        self.image_size = image_size
        
        if datasets is None:
            datasets = ['BUSI', 'ISIC2018', 'Kvasir-SEG']
        
        # 收集所有数据项
        self.data_items = []  # (image_path, mask_path, text_prompt, dataset_name)
        
        for dataset_name in datasets:
            if dataset_name not in self.DATASET_CONFIGS:
                print(f"Warning: Unknown dataset {dataset_name}")
                continue
            
            config = self.DATASET_CONFIGS[dataset_name]
            image_dir = os.path.join(data_root, config['image_dir'])
            mask_dir = os.path.join(data_root, config['mask_dir'])
            metadata_path = os.path.join(data_root, config['metadata']) if config['metadata'] else None
            
            # 获取该数据集的所有图像
            if not os.path.exists(image_dir):
                print(f"Warning: Image directory not found: {image_dir}")
                continue
            
            image_files = sorted([f for f in os.listdir(image_dir) 
                                  if f.endswith(('.png', '.jpg', '.jpeg'))])
            
            # 生成文本提示
            prompts = self._generate_prompts(dataset_name, image_files, metadata_path, config)
            
            # 添加到数据列表
            for image_file in image_files:
                base_name = os.path.splitext(image_file)[0]
                image_path = os.path.join(image_dir, image_file)
                
                # 确定掩码路径
                if config['mask_suffix'] == '':
                    # Kvasir-SEG: 掩码与图像同名
                    mask_path = os.path.join(mask_dir, image_file)
                else:
                    # BUSI, ISIC2018: 掩码有特殊后缀
                    mask_path = os.path.join(mask_dir, base_name + config['mask_suffix'] + '.png')
                
                text_prompt = prompts.get(image_file, f"{dataset_name} segmentation image")
                
                self.data_items.append({
                    'image_path': image_path,
                    'mask_path': mask_path,
                    'text_prompt': text_prompt,
                    'dataset_name': dataset_name
                })
        
        print(f"CombinedDataset: 加载了 {len(self.data_items)} 个样本 (来自 {datasets})")
        
        # 划分训练集和验证集（打乱后按比例划分）
        np.random.seed(42)  # 固定随机种子，保证可复现
        indices = np.random.permutation(len(self.data_items))
        train_size = int(len(self.data_items) * train_ratio)
        
        if split == 'train':
            self.indices = indices[:train_size]
        else:
            self.indices = indices[train_size:]
        
        print(f"  {split} 集: {len(self.indices)} 个样本")
        
        # 有标签/无标签划分（仅训练集）
        if split == 'train':
            labeled_size = int(len(self.indices) * labeled_ratio)
            labeled_indices = np.random.choice(len(self.indices), size=labeled_size, replace=False)
            self.labeled_mask = np.zeros(len(self.indices), dtype=bool)
            self.labeled_mask[labeled_indices] = True
            print(f"  有标签: {labeled_size} 个, 无标签: {len(self.indices) - labeled_size} 个")
        else:
            # 验证集全部当作有标签
            self.labeled_mask = np.ones(len(self.indices), dtype=bool)
    
    def _generate_prompts(self, dataset_name, image_files, metadata_path, config):
        """为数据集中的图像生成文本提示"""
        prompts = {}
        
        if metadata_path and os.path.exists(metadata_path):
            # 从 metadata.csv 读取
            try:
                df = pd.read_csv(metadata_path)
                for idx, row in df.iterrows():
                    filename = row['filename']
                    if filename in image_files:
                        prompts[filename] = config['prompt_generator'](row)
            except Exception as e:
                print(f"Warning: Failed to read metadata {metadata_path}: {e}")
        
        # 如果没有 metadata 或读取失败，使用默认提示
        for image_file in image_files:
            if image_file not in prompts:
                prompts[image_file] = config['prompt_generator']({})
        
        return prompts
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        """
        返回数据项
        
        返回:
            对于有标签样本: (image, mask, text_prompt)
            对于无标签样本: (weak_image, strong_image, text_prompt)
        """
        item_idx = self.indices[idx]
        item = self.data_items[item_idx]
        is_labeled = self.labeled_mask[idx]
        
        # 加载图像
        image = Image.open(item['image_path']).convert('RGB')
        text_prompt = item['text_prompt']
        
        # 弱增强和强增强变换
        weak_transform, strong_transform = get_semi_supervised_transforms(self.image_size)
        
        # 验证集始终返回有标签格式；训练集根据 is_labeled 决定
        if self.split == 'val' or is_labeled:
            # 有标签样本：加载掩码，返回 (weak_image, mask, text_prompt)
            mask = Image.open(item['mask_path']).convert('L')
            mask = np.array(mask) > 0
            mask = Image.fromarray(mask.astype(np.uint8) * 255)
            
            # 应用弱增强
            weak_image = weak_transform(image)
            mask = transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor()
            ])(mask)
            
            return weak_image, mask, text_prompt
        
        else:
            # 无标签样本：返回 (weak_image, strong_image, text_prompt)
            weak_image = weak_transform(image)
            strong_image = strong_transform(image)
            
            return weak_image, strong_image, text_prompt
    
    def get_transforms(self):
        """获取基础变换（用于评估）"""
        return transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor()
        ])


class CombinedSemiSupervisedDataset(Dataset):
    """
    合并半监督数据集：返回适合半监督学习的数据格式
    
    返回格式:
        - 有标签样本: (image, mask, text)
        - 无标签样本: (weak_image, strong_image, text)
    """
    
    def __init__(self, data_root, datasets=None, labeled_ratio=0.2, image_size=256):
        self.combined_dataset = CombinedDataset(
            data_root=data_root,
            datasets=datasets,
            split='train',
            train_ratio=1.0,  # 全部作为训练数据
            labeled_ratio=labeled_ratio,
            image_size=image_size
        )
        self.image_size = image_size
    
    def __len__(self):
        return len(self.combined_dataset)
    
    def __getitem__(self, idx):
        return self.combined_dataset[idx]


def create_combined_data_loaders(data_root, datasets=None, labeled_ratio=0.2, 
                                  batch_size=8, image_size=256, train_ratio=0.8):
    """
    创建合并数据集的数据加载器
    
    参数:
        data_root: 数据根目录
        datasets: 要合并的数据集列表
        labeled_ratio: 有标签样本比例
        batch_size: 批次大小
        image_size: 图像大小
        train_ratio: 训练集比例
    
    返回:
        labeled_loader: 有标签数据加载器
        unlabeled_loader: 无标签数据加载器
        val_loader: 验证数据加载器
    """
    # 创建合并数据集
    train_dataset = CombinedDataset(
        data_root=data_root,
        datasets=datasets,
        split='train',
        train_ratio=train_ratio,
        labeled_ratio=labeled_ratio,
        image_size=image_size
    )
    
    val_dataset = CombinedDataset(
        data_root=data_root,
        datasets=datasets,
        split='val',
        train_ratio=train_ratio,
        image_size=image_size
    )
    
    # 划分有标签和无标签数据索引
    labeled_indices = train_dataset.labeled_mask.nonzero()[0]
    unlabeled_indices = (~train_dataset.labeled_mask).nonzero()[0]
    
    print(f"\n数据划分统计:")
    print(f"  训练集总数: {len(train_dataset)}")
    print(f"  有标签样本: {len(labeled_indices)}")
    print(f"  无标签样本: {len(unlabeled_indices)}")
    print(f"  验证集总数: {len(val_dataset)}")
    
    # 创建数据加载器
    labeled_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=torch.utils.data.SubsetRandomSampler(labeled_indices),
        num_workers=4
    )
    
    unlabeled_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=torch.utils.data.SubsetRandomSampler(unlabeled_indices),
        num_workers=4
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4
    )
    
    return labeled_loader, unlabeled_loader, val_loader


# 保留原有的单数据集函数，方便单独训练某个数据集
def get_transforms(image_size=256, is_train=True):
    """
    获取数据变换
    
    参数:
        image_size: 图像大小
        is_train: 是否为训练集
    
    返回:
        transform: 数据变换函数
    """
    if is_train:
        def train_transform(image, mask=None):
            base_transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor()
            ])
            
            image = base_transform(image)
            
            if mask:
                mask = transforms.Compose([
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor()
                ])(mask)
                return image, mask
            else:
                return image
        
        return train_transform
    else:
        def test_transform(image, mask=None):
            base_transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor()
            ])
            
            image = base_transform(image)
            
            if mask:
                mask = transforms.Compose([
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor()
                ])(mask)
                return image, mask
            else:
                return image
        
        return test_transform


def get_semi_supervised_transforms(image_size=256):
    """
    获取半监督学习的弱增强和强增强变换
    
    返回:
        weak_transform: 弱增强变换
        strong_transform: 强增强变换
    """
    # 弱增强（仅调整大小和标准化）
    weak_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor()
    ])
    
    # 强增强（包含随机翻转、旋转、亮度对比度调整等）
    strong_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.1),
        transforms.ToTensor()
    ])
    
    return weak_transform, strong_transform


# ============================================================================
# 以下是原有的单数据集相关代码，保留以兼容单独训练
# ============================================================================

class MedicalImageDataset(Dataset):
    """
    医学图像分割数据集
    """
    def __init__(self, image_dir, mask_dir=None, metadata_path=None, dataset_name=None, transforms=None, text_prompts=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.metadata_path = metadata_path
        self.dataset_name = dataset_name
        self.transforms = transforms
        self.text_prompts = text_prompts
        
        self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        
        if metadata_path and dataset_name and not text_prompts:
            if os.path.exists(metadata_path):
                self.text_prompts = self._get_prompts_from_metadata()
            elif dataset_name == 'Kvasir-SEG':
                self.text_prompts = self._get_kvasir_default_prompts()
    
    def _get_kvasir_default_prompts(self):
        prompts = {}
        for filename in self.image_files:
            prompts[filename] = "Colorectal polyp segmentation in colonoscopy image"
        return prompts
    
    def _get_prompts_from_metadata(self):
        df = pd.read_csv(self.metadata_path)
        prompts = {}
        
        if self.dataset_name == 'BUSI':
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
        
        elif self.dataset_name == 'ISIC2018':
            for idx, row in df.iterrows():
                filename = row['filename']
                label = row['label']
                prompt = f"Skin lesion segmentation of {label}"
                prompts[filename] = prompt
        
        elif self.dataset_name == 'Kvasir-SEG':
            for idx, row in df.iterrows():
                filename = row['filename']
                label = row['label']
                prompt = "Colorectal polyp segmentation in colonoscopy image"
                prompts[filename] = prompt
        
        return prompts
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        image_name = self.image_files[idx]
        image_path = os.path.join(self.image_dir, image_name)
        
        image = Image.open(image_path).convert('RGB')
        text_prompt = self.text_prompts.get(image_name, f"{self.dataset_name} segmentation image")
        
        mask = None
        if self.mask_dir:
            base_name = os.path.splitext(image_name)[0]
            
            if self.dataset_name == 'Kvasir-SEG':
                mask_ext = '.jpg'
                mask_path = os.path.join(self.mask_dir, base_name + mask_ext)
            elif self.dataset_name == 'BUSI':
                mask_ext = '.png'
                mask_path = os.path.join(self.mask_dir, base_name + '_mask' + mask_ext)
            elif self.dataset_name == 'ISIC2018':
                mask_ext = '.png'
                mask_path = os.path.join(self.mask_dir, base_name + '_segmentation' + mask_ext)
            else:
                mask_ext = '.png'
                mask_path = os.path.join(self.mask_dir, base_name + mask_ext)
            
            mask = Image.open(mask_path).convert('L')
            mask = np.array(mask) > 0
            mask = Image.fromarray(mask.astype(np.uint8) * 255)
        
        if self.transforms:
            if mask is not None:
                image, mask = self.transforms(image, mask)
            else:
                image = self.transforms(image)
        
        if mask is not None:
            return image, mask, text_prompt
        else:
            return image, text_prompt


class SemiSupervisedDataset(Dataset):
    """
    半监督学习数据集：返回弱增强和强增强的图像
    
    用于 FixMatch 风格的一致性正则化训练
    """
    def __init__(self, image_dir, metadata_path=None, dataset_name=None, 
                 weak_transform=None, strong_transform=None):
        self.image_dir = image_dir
        self.metadata_path = metadata_path
        self.dataset_name = dataset_name
        
        self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        
        self.weak_transform = weak_transform
        self.strong_transform = strong_transform
        
        if metadata_path and dataset_name:
            if os.path.exists(metadata_path):
                self.text_prompts = self._get_prompts_from_metadata()
            elif dataset_name == 'Kvasir-SEG':
                self.text_prompts = self._get_kvasir_default_prompts()
        else:
            self.text_prompts = {}
            for f in self.image_files:
                self.text_prompts[f] = f"{dataset_name} segmentation image"
    
    def _get_kvasir_default_prompts(self):
        prompts = {}
        for filename in self.image_files:
            prompts[filename] = "Colorectal polyp segmentation in colonoscopy image"
        return prompts
    
    def _get_prompts_from_metadata(self):
        df = pd.read_csv(self.metadata_path)
        prompts = {}
        
        if self.dataset_name == 'BUSI':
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
        
        elif self.dataset_name == 'ISIC2018':
            for idx, row in df.iterrows():
                filename = row['filename']
                label = row['label']
                prompt = f"Skin lesion segmentation of {label}"
                prompts[filename] = prompt
        
        elif self.dataset_name == 'Kvasir-SEG':
            for idx, row in df.iterrows():
                filename = row['filename']
                label = row['label']
                prompt = "Colorectal polyp segmentation in colonoscopy image"
                prompts[filename] = prompt
        
        return prompts
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        image_name = self.image_files[idx]
        image_path = os.path.join(self.image_dir, image_name)
        
        image = Image.open(image_path).convert('RGB')
        text_prompt = self.text_prompts.get(image_name, f"{self.dataset_name} segmentation image")
        
        weak_image = self.weak_transform(image)
        strong_image = self.strong_transform(image)
        
        return weak_image, strong_image, text_prompt


def create_data_loaders(data_root, dataset_name, labeled_ratio=0.2, batch_size=8, image_size=256):
    """
    创建单数据集的数据加载器
    
    参数:
        data_root: 数据根目录
        dataset_name: 数据集名称
        labeled_ratio: 有标签样本比例
        batch_size: 批次大小
        image_size: 图像大小
    
    返回:
        labeled_loader: 有标签数据加载器
        unlabeled_loader: 无标签数据加载器（返回 weak_image, strong_image, texts）
        test_loader: 测试数据加载器
    """
    dataset_path = os.path.join(data_root, dataset_name)
    image_dir = os.path.join(dataset_path, 'images')
    mask_dir = os.path.join(dataset_path, 'masks')
    metadata_path = os.path.join(dataset_path, 'metadata.csv')
    
    image_files = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
    total_images = len(image_files)
    
    labeled_size = int(total_images * labeled_ratio)
    labeled_indices = np.random.choice(total_images, size=labeled_size, replace=False)
    unlabeled_indices = np.setdiff1d(np.arange(total_images), labeled_indices)
    
    train_transform = get_transforms(image_size, is_train=True)
    test_transform = get_transforms(image_size, is_train=False)
    
    weak_transform, strong_transform = get_semi_supervised_transforms(image_size)
    
    labeled_image_files = [image_files[i] for i in labeled_indices]
    labeled_dataset = MedicalImageDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        metadata_path=metadata_path,
        dataset_name=dataset_name,
        transforms=train_transform
    )
    
    unlabeled_image_files = [image_files[i] for i in unlabeled_indices]
    unlabeled_dataset = SemiSupervisedDataset(
        image_dir=image_dir,
        metadata_path=metadata_path,
        dataset_name=dataset_name,
        weak_transform=weak_transform,
        strong_transform=strong_transform
    )
    
    test_dataset = MedicalImageDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        metadata_path=metadata_path,
        dataset_name=dataset_name,
        transforms=test_transform
    )
    
    labeled_loader = DataLoader(
        labeled_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4
    )
    
    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4
    )
    
    return labeled_loader, unlabeled_loader, test_loader
