# 数据配置
data_root = './data'
dataset_name = 'BUSI'   # 可选: BUSI, ISIC2018, Kvasir-SEG
labeled_ratio = 1.0     # 有标签样本比例

# 模型配置
image_size = 256
batch_size = 64
text_embed_dim = 256

# 训练配置
epochs = 100
lr = 1e-4
consistency_weight = 0.5   # 伪标签损失权重
clip_weight = 0.1           # 对比损失权重
pseudo_threshold = 0.8      # 伪标签置信度阈值

# 设备配置
device = 'cuda'

# 日志与保存配置
log_dir = './logs'
checkpoint_dir = './checkpoints'
save_interval = 10  # 每多少个epoch保存一次模型

# 消融实验配置
ablation = 'full'  # 可选: baseline, pseudo_only, text_only, full