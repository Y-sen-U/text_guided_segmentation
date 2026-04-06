# Text-Guided Semi-Supervised Medical Image Segmentation

## 项目概述

本项目实现了一个基于文本引导的半监督医学图像分割系统，使用 CLIP/MedCLIP 文本编码器进行图像-文本特征融合，支持三个医学图像分割数据集的联合训练。

## 数据集文本指令

每个数据集使用特定的文本提示（Text Prompts）来引导图像分割模型。文本提示在训练过程中与图像特征进行融合，提升模型对医学图像的理解能力。

### 1. BUSI (Breast Ultrasound Images)

| 类别 | 文本提示 | 样本数量 |
|------|----------|----------|
| benign (良性) | `A benign breast tumor in ultrasound image` | ~437 |
| malignant (恶性) | `A malignant breast tumor in ultrasound image` | ~210 |
| normal (正常) | `A normal breast in ultrasound image` | ~133 |

**说明**: BUSI 数据集的文本提示**按样本类别分配**，每个图像根据其诊断标签（benign/malignant/normal）获得对应的文本描述。

---

### 2. ISIC2018 (Skin Lesion Segmentation)

| 类别 | 文本提示 | 样本数量 |
|------|----------|----------|
| skin_lesion (皮肤病变) | `Skin lesion segmentation: skin_lesion` | 2594 |

**说明**: ISIC2018 数据集所有图像使用**相同的文本提示**，因为元数据中所有样本的标签均为 `skin_lesion`。

---

### 3. Kvasir-SEG (Colorectal Polyp Segmentation)

| 类别 | 文本提示 | 样本数量 |
|------|----------|----------|
| polyp (息肉) | `Colorectal polyp segmentation in colonoscopy image` | 1000 |

**说明**: Kvasir-SEG 数据集**没有元数据文件**，因此所有图像使用**统一的默认文本提示**。

---

## 训练脚本使用说明

### 前提条件

1. 确保已安装所有依赖：
```bash
pip install -r requirements.txt
```

2. 确保数据目录结构正确：
```
data/
├── BUSI/
│   ├── images/
│   ├── masks/
│   └── metadata.csv
├── ISIC2018/
│   ├── images/ (符号链接到 ISIC2018_Task1-2_Training_Input)
│   ├── masks/  (符号链接到 ISIC2018_Task1_Training_GroundTruth)
│   └── metadata.csv
└── Kvasir-SEG/
    ├── images/
    └── masks/
```

### 配置文件

主要配置项在 `config.py` 中：

```python
# 数据配置
data_root = './data'
labeled_ratio = 1.0     # 有标签样本比例 (0.0-1.0)

# 模型配置
image_size = 256
batch_size = 64         # 根据显存调整，CPU训练建议 4-8
text_embed_dim = 256

# 训练配置
epochs = 100
lr = 1e-4
consistency_weight = 0.5   # 伪标签损失权重
clip_weight = 0.1          # 对比损失权重
pseudo_threshold = 0.8      # 伪标签置信度阈值
```

### 运行命令

#### 1. 合并数据集训练（推荐）

同时训练三个数据集的组合模型：

```bash
python train.py --datasets BUSI,ISIC2018,Kvasir-SEG
```

**参数说明**:
- `--datasets`: 逗号分隔的数据集列表
- 可用数据集: `BUSI`, `ISIC2018`, `Kvasir-SEG`

**输出示例**:
```
训练模式: 合并数据集
数据集: BUSI_ISIC2018_Kvasir-SEG
训练集总数: 3499
有标签样本: 3499
无标签样本: 0
```

#### 2. 单数据集训练

单独训练某个数据集的模型：

```bash
python train.py --dataset BUSI
```

**可用数据集**: `BUSI`, `ISIC2018`, `Kvasir-SEG`

#### 3. 命令行参数覆盖配置

可通过命令行覆盖 `config.py` 中的设置：

```bash
python train.py --datasets BUSI,ISIC2018,Kvasir-SEG \
    --labeled_ratio 0.2 \
    --ablation full
```

**可用参数**:
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--config` | 配置文件路径 | `config.py` |
| `--dataset` | 单数据集模式 | `None` |
| `--datasets` | 合并数据集模式 | `None` |
| `--labeled_ratio` | 有标签样本比例 | `0.2` |
| `--ablation` | 消融实验类型 | `full` |

### 半监督学习设置

`labeled_ratio` 参数控制有标签/无标签样本的划分：

| labeled_ratio | 有标签样本 | 无标签样本 | 说明 |
|---------------|-----------|-----------|------|
| 0.2 | 700 (20%) | 2800 (80%) | 标准半监督 |
| 0.5 | 1750 (50%) | 1750 (50%) | 对半划分 |
| 1.0 | 3499 (100%) | 0 (0%) | 全监督学习 |

### 数据划分统计

当使用合并数据集模式时：

| 指标 | 数值 |
|------|------|
| 总样本数 | 4374 |
| 训练集 (80%) | 3499 |
| 验证集 (20%) | 875 |
| 每 epoch iterations (batch_size=64) | ~55 |

## 模型架构

TextGuidedUNet 由以下模块组成：

1. **U-Net**: 图像分割骨干网络
2. **Text Encoder (CLIP)**: 冻结的文本编码器，输出文本嵌入
3. **Fusion Module**: 图像-文本特征融合模块
4. **Image Projection**: 图像特征投影模块

**可训练参数分布**:

| 模块 | 参数数量 | 可训练 |
|------|----------|--------|
| unet | 31,037,633 | ✅ |
| text_encoder | 63,297,280 | ❌ (冻结) |
| fusion_module | 3,411,968 | ✅ |
| image_projection | 262,400 | ✅ |
| **总计** | **98,009,281** | ~34.7M 可训练 |

## 输出文件

训练完成后会在以下目录生成文件：

```
checkpoints/
├── best_model_BUSI_ISIC2018_Kvasir-SEG.pth    # 最佳模型
└── model_epoch_{n}.pth                          # 定期保存

logs/
└── training_{dataset}_{timestamp}.log           # 训练日志
```

## 注意事项

1. **CUDA/CPU**: 代码会自动检测设备，若 CUDA 不可用会自动切换到 CPU
2. **批量大小**: CPU 训练建议 `batch_size=4-8`，GPU 训练可用 `batch_size=32-64`
3. **文本提示**: 文本提示在训练前已根据元数据确定，每个样本在训练过程中使用固定的文本描述
4. **随机种子**: 数据集划分使用固定随机种子 (42) 保证可复现性
