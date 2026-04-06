import os
import pandas as pd
from PIL import Image

def check_dataset(dataset_name, data_root):
    """
    检查数据集是否正确准备
    """
    dataset_path = os.path.join(data_root, dataset_name)
    image_dir = os.path.join(dataset_path, 'images')
    mask_dir = os.path.join(dataset_path, 'masks')
    metadata_path = os.path.join(dataset_path, 'metadata.csv')
    
    print(f"\n{'='*60}")
    print(f"检查数据集: {dataset_name}")
    print(f"{'='*60}")
    
    # 检查目录是否存在
    if not os.path.exists(dataset_path):
        print(f"❌ 数据集目录不存在: {dataset_path}")
        return False
    
    if not os.path.exists(image_dir):
        print(f"❌ 图像目录不存在: {image_dir}")
        return False
    
    if not os.path.exists(metadata_path):
        print(f"❌ 元数据文件不存在: {metadata_path}")
        return False
    
    # 读取元数据
    df = pd.read_csv(metadata_path)
    print(f"✓ 元数据文件加载成功，共 {len(df)} 条记录")
    print(f"  列名: {list(df.columns)}")
    
    # 获取所有图像文件
    image_files = [f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    print(f"✓ 图像目录中共有 {len(image_files)} 张图像")
    
    # 检查掩码目录
    if os.path.exists(mask_dir):
        mask_files = [f for f in os.listdir(mask_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        print(f"✓ 掩码目录中共有 {len(mask_files)} 个掩码")
    else:
        print(f"⚠️ 掩码目录不存在")
    
    # 抽样检查几个图像
    print(f"\n抽样检查前5张图像:")
    for i, row in df.head(5).iterrows():
        filename = row['filename']
        image_path = os.path.join(image_dir, filename)
        
        if os.path.exists(image_path):
            try:
                img = Image.open(image_path)
                print(f"  ✓ {filename}: {img.size} {img.mode}")
            except Exception as e:
                print(f"  ❌ {filename}: 加载失败 - {e}")
        else:
            print(f"  ❌ {filename}: 文件不存在")
    
    return True

def main():
    data_root = './data'
    
    datasets = ['BUSI', 'ISIC2018', 'Kvasir-SEG']
    
    print("开始检查所有数据集...")
    
    for dataset_name in datasets:
        check_dataset(dataset_name, data_root)
    
    print(f"\n{'='*60}")
    print("数据检查完成！")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()