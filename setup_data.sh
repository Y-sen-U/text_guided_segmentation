# echo "========================================="
# echo "   文本引导的半监督医学图像分割"
# echo "   数据一键解压脚本"
# echo "========================================="

# cd /mnt/afs2/yinsen/text_guided_segmentation/data

# # ==========================================
# # 1. 处理 ISIC2018 数据集
# # ==========================================
# echo ""
# echo "📁 处理 ISIC2018 (皮肤病变分割)"
# echo "-----------------------------------------"

# cd ISIC2018

# # 检查是否已解压
# if [ -d "images" ] && [ "$(ls -A images 2>/dev/null)" ]; then
#     echo "✅ ISIC2018 已解压，跳过"
# else
#     echo "解压训练图像..."
#     unzip -q ISIC2018_Task1-2_Training_Input.zip -d temp_images
#     mkdir -p images
#     mv temp_images/*.jpg images/ 2>/dev/null
#     rm -rf temp_images
    
#     echo "下载并解压训练掩码..."
#     curl -L -o mask.zip https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task1_Training_GroundTruth.zip
#     unzip -q mask.zip -d temp_masks
#     mkdir -p masks
#     mv temp_masks/*.png masks/ 2>/dev/null
#     rm -rf temp_masks mask.zip
    
#     echo "✅ ISIC2018 解压完成"
# fi

# # 生成 metadata.csv
# if [ ! -f "metadata.csv" ]; then
#     echo "生成 metadata.csv..."
#     echo "filename,label" > metadata.csv
#     for img in images/*.jpg; do
#         fname=$(basename "$img")
#         echo "$fname,skin_lesion" >> metadata.csv
#     done
#     echo "✅ metadata.csv 生成完成 ($(wc -l < metadata.csv) 行)"
# fi

# echo "ISIC2018 统计:"
# echo "  图像: $(ls images/ | wc -l)"
# echo "  掩码: $(ls masks/ | wc -l)"

# cd ..

# # ==========================================
# # 2. 处理 Kvasir-SEG 数据集
# # ==========================================
# echo ""
# echo "📁 处理 Kvasir-SEG (息肉分割)"
# echo "-----------------------------------------"

# cd Kvasir-SEG

# # 检查是否已解压
# if [ -d "images" ] && [ "$(ls -A images 2>/dev/null)" ]; then
#     echo "✅ Kvasir-SEG 已解压，跳过"
# else
#     echo "解压 Kvasir v2 数据集..."
#     unzip -q kvasir-dataset-v2.zip -d kvasir_temp
    
#     mkdir -p images masks
    
#     # 查找并复制所有图像和掩码
#     find kvasir_temp -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) | while read file; do
#         if [[ "$(basename "$file")" == *"mask"* ]] || [[ "$(basename "$file")" == *"Mask"* ]]; then
#             cp "$file" masks/ 2>/dev/null
#         else
#             cp "$file" images/ 2>/dev/null
#         fi
#     done
    
#     rm -rf kvasir_temp
#     echo "✅ Kvasir-SEG 解压完成"
# fi

# # 生成 metadata.csv
# if [ ! -f "metadata.csv" ]; then
#     echo "生成 metadata.csv..."
#     echo "filename,label" > metadata.csv
#     for img in images/*.jpg images/*.jpeg images/*.png 2>/dev/null; do
#         [ -f "$img" ] || continue
#         fname=$(basename "$img")
#         echo "$fname,polyp" >> metadata.csv
#     done
#     echo "✅ metadata.csv 生成完成 ($(wc -l < metadata.csv) 行)"
# fi

# echo "Kvasir-SEG 统计:"
# echo "  图像: $(ls images/ | wc -l)"
# echo "  掩码: $(ls masks/ | wc -l)"

# cd ..

# # ==========================================
# # 3. 验证 BUSI 数据集
# # ==========================================
# echo ""
# echo "📁 验证 BUSI (乳腺超声分割)"
# echo "-----------------------------------------"

# cd BUSI

# echo "BUSI 统计:"
# echo "  图像: $(ls images/ | wc -l)"
# echo "  掩码: $(ls masks/ | wc -l)"
# echo "  metadata: $(wc -l < metadata.csv) 行"

# cd ..

# # ==========================================
# # 4. 最终汇总
# # ==========================================
# echo ""
# echo "========================================="
# echo "           数据准备完成！"
# echo "========================================="
# echo ""
# echo "📊 数据集汇总:"
# echo "  BUSI:        $(ls BUSI/images/ | wc -l) 图像, $(ls BUSI/masks/ | wc -l) 掩码"
# echo "  ISIC2018:    $(ls ISIC2018/images/ | wc -l) 图像, $(ls ISIC2018/masks/ | wc -l) 掩码"
# echo "  Kvasir-SEG:  $(ls Kvasir-SEG/images/ | wc -l) 图像, $(ls Kvasir-SEG/masks/ | wc -l) 掩码"
# echo ""
# echo "🤖 模型检查:"
# if [ -f "../models/pretrained/clip/ViT-B-32.pt" ]; then
#     echo "  CLIP 模型: ✅ 已就绪"
# else
#     echo "  CLIP 模型: ❌ 未找到"
# fi
# echo ""
# echo "========================================="
# echo "下一步: 运行 python train.py 开始训练"
# echo "========================================="

echo "========================================="
echo "   文本引导的半监督医学图像分割"
echo "   数据一键解压脚本"
echo "========================================="

cd /mnt/afs2/yinsen/text_guided_segmentation/data

# ==========================================
# 1. 处理 ISIC2018 数据集
# ==========================================
echo ""
echo "📁 处理 ISIC2018 (皮肤病变分割)"
echo "-----------------------------------------"

cd ISIC2018

# 检查是否已解压
if [ -d "images" ] && [ "$(ls -A images 2>/dev/null)" ]; then
    echo "✅ ISIC2018 已解压，跳过"
else
    echo "解压训练图像..."
    unzip -q ISIC2018_Task1-2_Training_Input.zip -d temp_images
    mkdir -p images
    mv temp_images/*.jpg images/ 2>/dev/null
    rm -rf temp_images
    
    echo "下载并解压训练掩码..."
    curl -L -o mask.zip https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task1_Training_GroundTruth.zip
    unzip -q mask.zip -d temp_masks
    mkdir -p masks
    mv temp_masks/*.png masks/ 2>/dev/null
    rm -rf temp_masks mask.zip
    
    echo "✅ ISIC2018 解压完成"
fi

# 生成 metadata.csv
if [ ! -f "metadata.csv" ]; then
    echo "生成 metadata.csv..."
    echo "filename,label" > metadata.csv
    # 修复：添加文件存在性检查
    for img in images/*.jpg; do
        if [ -f "$img" ]; then
            fname=$(basename "$img")
            echo "$fname,skin_lesion" >> metadata.csv
        fi
    done
    echo "✅ metadata.csv 生成完成 ($(wc -l < metadata.csv) 行)"
fi

echo "ISIC2018 统计:"
echo "  图像: $(ls images/ 2>/dev/null | wc -l)"
echo "  掩码: $(ls masks/ 2>/dev/null | wc -l)"

cd ..

# ==========================================
# 2. 处理 Kvasir-SEG 数据集
# ==========================================
echo ""
echo "📁 处理 Kvasir-SEG (息肉分割)"
echo "-----------------------------------------"

cd Kvasir-SEG

# 检查是否已解压
if [ -d "images" ] && [ "$(ls -A images 2>/dev/null)" ]; then
    echo "✅ Kvasir-SEG 已解压，跳过"
else
    echo "解压 Kvasir v2 数据集..."
    unzip -q kvasir-dataset-v2.zip -d kvasir_temp
    
    mkdir -p images masks
    
    # 查找并复制所有图像和掩码
    find kvasir_temp -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) | while read file; do
        if [[ "$(basename "$file")" == *"mask"* ]] || [[ "$(basename "$file")" == *"Mask"* ]]; then
            cp "$file" masks/ 2>/dev/null
        else
            cp "$file" images/ 2>/dev/null
        fi
    done
    
    rm -rf kvasir_temp
    echo "✅ Kvasir-SEG 解压完成"
fi

# 生成 metadata.csv - 这里是修复的关键部分
if [ ! -f "metadata.csv" ]; then
    echo "生成 metadata.csv..."
    echo "filename,label" > metadata.csv
    
    # 方法1：使用数组（推荐）
    shopt -s nullglob  # 如果没有匹配的文件，展开为空
    img_files=(images/*.jpg images/*.jpeg images/*.png)
    for img in "${img_files[@]}"; do
        if [ -f "$img" ]; then
            fname=$(basename "$img")
            echo "$fname,polyp" >> metadata.csv
        fi
    done
    shopt -u nullglob  # 恢复默认设置
    
    echo "✅ metadata.csv 生成完成 ($(wc -l < metadata.csv) 行)"
fi

echo "Kvasir-SEG 统计:"
echo "  图像: $(ls images/ 2>/dev/null | wc -l)"
echo "  掩码: $(ls masks/ 2>/dev/null | wc -l)"

cd ..

# ==========================================
# 3. 验证 BUSI 数据集
# ==========================================
echo ""
echo "📁 验证 BUSI (乳腺超声分割)"
echo "-----------------------------------------"

cd BUSI

echo "BUSI 统计:"
echo "  图像: $(ls images/ 2>/dev/null | wc -l)"
echo "  掩码: $(ls masks/ 2>/dev/null | wc -l)"
echo "  metadata: $(wc -l < metadata.csv) 行"

cd ..

# ==========================================
# 4. 最终汇总
# ==========================================
echo ""
echo "========================================="
echo "           数据准备完成！"
echo "========================================="
echo ""
echo "📊 数据集汇总:"
echo "  BUSI:        $(ls BUSI/images/ 2>/dev/null | wc -l) 图像, $(ls BUSI/masks/ 2>/dev/null | wc -l) 掩码"
echo "  ISIC2018:    $(ls ISIC2018/images/ 2>/dev/null | wc -l) 图像, $(ls ISIC2018/masks/ 2>/dev/null | wc -l) 掩码"
echo "  Kvasir-SEG:  $(ls Kvasir-SEG/images/ 2>/dev/null | wc -l) 图像, $(ls Kvasir-SEG/masks/ 2>/dev/null | wc -l) 掩码"
echo ""
echo "🤖 模型检查:"
if [ -f "../models/pretrained/clip/ViT-B-32.pt" ]; then
    echo "  CLIP 模型: ✅ 已就绪"
else
    echo "  CLIP 模型: ❌ 未找到"
fi
echo ""
echo "========================================="
echo "下一步: 运行 python train.py 开始训练"
echo "========================================="