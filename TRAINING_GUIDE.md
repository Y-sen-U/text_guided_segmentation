# 训练指南

## 目录

1. [环境准备](#环境准备)
2. [数据检查](#数据检查)
3. [配置文件](#配置文件)
4. [开始训练](#开始训练)
5. [监控训练](#监控训练)
6. [测试模型](#测试模型)
7. [常见问题](#常见问题)

---

## 1. 环境准备 <a name="环境准备"></a>

### 安装依赖

```bash
pip install -r requirements.txt
```

如果安装 `medclip` 失败，可以回退到标准 CLIP：

```bash
pip install transformers torch torchvision
```

### 预训练模型

您的预训练模型已准备好：
- `models/pretrained/Bio_ClinicalBERT/` - BioClinicalBERT 文本编码器
- `models/pretrained/clip/ViT-B-32.pt` - CLIP 视觉编码器

---

## 2. 数据检查 <a name="数据检查"></a>

运行数据检查脚本，确保数据格式正确：

```bash
python check_data.py
```

预期输出：
```
开始检查所有数据集...

============================================================
检查数据集: BUSI
============================================================
✓ 元数据文件加载成功，共 780 条记录
  列名: ['filename', 'label']
✓ 图像目录中共有 780 张图像
✓ 掩码目录中共有 780+ 个掩码

抽样检查前5张图像:
  ✓ benign (1).png: (559, 417) RGB
  ✓ benign (10).png: (559, 417) RGB
  ...

============================================================
检查数据集: ISIC2018
============================================================
...

============================================================
检查数据集: Kvasir-SEG
============================================================
...

============================================================
数据检查完成！
============================================================
```

---

## 3. 配置文件 <a name="配置文件"></a>

编辑 `config.py` 调整训练参数：

```python
# 数据
data_root = './data'
dataset_name = 'BUSI'   # 可选: BUSI, ISIC2018, Kvasir-SEG
labeled_ratio = 0.2     # 有标签样本比例（20%）

# 模型
image_size = 256
batch_size = 8          # 根据显存调整
text_embed_dim = 256

# 训练
epochs = 100
lr = 1e-4
consistency_weight = 0.5   # 伪标签损失权重
clip_weight = 0.1           # 对比损失权重
pseudo_threshold = 0.8      # 伪标签置信度阈值

# 设备
device = 'cuda'            # 或 'cpu'

# 日志与保存
log_dir = './logs'
checkpoint_dir = './checkpoints'
save_interval = 10          # 每10个epoch保存一次
```

---

## 4. 开始训练 <a name="开始训练"></a>

### 4.1 完整训练（文本引导 + 半监督）

```bash
python train.py --config config.py --dataset BUSI --labeled_ratio 0.2
```

### 4.2 消融实验

```bash
# 仅监督基线（不使用半监督和文本引导）
python train.py --config config.py --dataset BUSI --labeled_ratio 0.2 --ablation baseline

# 仅伪标签（无文本引导）
python train.py --config config.py --dataset BUSI --labeled_ratio 0.2 --ablation pseudo_only

# 仅文本引导（无伪标签）
python train.py --config config.py --dataset BUSI --labeled_ratio 0.2 --ablation text_only

# 完整方法
python train.py --config config.py --dataset BUSI --labeled_ratio 0.2 --ablation full
```

### 4.3 训练输出示例

```
Loading BUSI dataset...
Initializing model...
Starting training...
Epoch 1/100
  0%|          | 0/10 [00:00<?, ?it/s]
loss: 0.682 | supervised_loss: 0.582 | consistency_loss: 0.100 | clip_loss: 0.050
Evaluating model...
Epoch 1 Evaluation Results:
  dice: 0.5234
  iou: 0.3567
  precision: 0.6123
  recall: 0.4892
  accuracy: 0.8234
Best model saved with Dice: 0.5234
```

---

## 5. 监控训练 <a name="监控训练"></a>

### 5.1 TensorBoard

训练过程中，损失和指标会自动记录到 TensorBoard：

```bash
tensorboard --logdir ./logs
```

然后在浏览器中打开 `http://localhost:6006`

### 5.2 检查点

模型检查点保存在 `checkpoints/` 目录：

```
checkpoints/
├── best_model_BUSI.pth          # 最佳模型（Dice最高）
├── model_epoch_10.pth           # 第10轮模型
├── model_epoch_20.pth           # 第20轮模型
└── ...
```

---

## 6. 测试模型 <a name="测试模型"></a>

### 6.1 评估模型

```bash
python test.py --checkpoint checkpoints/best_model_BUSI.pth --dataset BUSI --split test
```

预期输出：
```
Loading BUSI test dataset...
Initializing model...
Loading checkpoint from checkpoints/best_model_BUSI.pth...
Starting evaluation...
100%|██████████| 10/10 [00:30<00:00, ?it/s]
Test Results:
  dice: 0.8034
  iou: 0.6589
  precision: 0.8212
  recall: 0.7945
  accuracy: 0.9345
Results saved to results/BUSI_test_results.csv
```

### 6.2 可视化结果

```bash
python utils/visualization.py --checkpoint checkpoints/best_model_BUSI.pth --dataset BUSI --num_samples 8
```

可视化结果保存在 `results/visualizations/` 目录。

---

## 7. 常见问题 <a name="常见问题"></a>

### Q1: 显存不足 (CUDA out of memory)

**解决方案：**
- 减小 `batch_size`（如改为 4 或 2）
- 减小 `image_size`（如改为 128）

```python
# config.py
batch_size = 4
image_size = 128
```

### Q2: 预训练模型下载失败

**解决方案：**
代码已配置使用本地预训练模型：

```python
# models/text_encoder.py
self.bert = AutoModel.from_pretrained("models/pretrained/Bio_ClinicalBERT")
```

### Q3: 数据集图像与掩码不匹配

**检查方法：**
```bash
python check_data.py
```

**常见原因：**
- 掩码文件名格式不同（如 `benign (1)_mask.png` vs `benign (1).png`）
- 部分图像没有对应的掩码

### Q4: 训练loss不下降

**可能原因：**
1. 学习率过高/过低
2. 数据预处理有问题
3. 模型架构不匹配

**调整建议：**
```python
# config.py
lr = 1e-4        # 尝试 1e-5
# 或
lr = 5e-5        # 尝试更小的学习率
```

### Q5: 如何使用其他数据集？

1. 按照以下目录结构组织数据：

```
data/
├── YourDataset/
│   ├── images/
│   │   ├── image1.png
│   │   └── image2.png
│   ├── masks/
│   │   ├── image1_mask.png
│   │   └── image2_mask.png
│   └── metadata.csv
```

2. 创建 `metadata.csv`：

```csv
filename,label
image1.png,class1
image2.png,class2
```

3. 在 `config.py` 中设置：

```python
dataset_name = 'YourDataset'
```

---

## 训练流程总结

```
1. 环境准备
   └── pip install -r requirements.txt

2. 数据检查
   └── python check_data.py

3. 配置参数
   └── 编辑 config.py

4. 开始训练
   └── python train.py --config config.py --dataset BUSI --labeled_ratio 0.2

5. 监控训练
   └── tensorboard --logdir ./logs

6. 测试评估
   └── python test.py --checkpoint checkpoints/best_model_BUSI.pth --dataset BUSI

7. 可视化结果
   └── python utils/visualization.py --checkpoint checkpoints/best_model_BUSI.pth --num_samples 8
```

祝您训练顺利！ 🚀