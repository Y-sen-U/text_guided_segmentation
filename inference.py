import torch
import torch.nn as nn
from PIL import Image
import numpy as np
import os
import glob
from tqdm import tqdm
import argparse

from models.fusion_module import TextGuidedUNet
from utils.preprocess import get_transforms

def load_model(checkpoint_path, device, text_embed_dim=256):
    model = TextGuidedUNet(
        in_channels=3,
        out_channels=1,
        features=[64, 128, 256, 512],
        text_embed_dim=text_embed_dim,
        clip_pretrained_path='models/pretrained/clip/ViT-B-32.pt'
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()
    
    return model

def get_text_prompt_for_image(image_name, dataset_name='ISIC2018'):
    if dataset_name == 'ISIC2018':
        return "Skin lesion segmentation: skin_lesion"
    elif dataset_name == 'BUSI':
        if 'benign' in image_name.lower():
            return "A benign breast tumor in ultrasound image"
        elif 'malignant' in image_name.lower():
            return "A malignant breast tumor in ultrasound image"
        else:
            return "A normal breast in ultrasound image"
    elif dataset_name == 'Kvasir-SEG':
        return "Colorectal polyp segmentation in colonoscopy image"
    return "Medical image segmentation"

def inference_single_image(model, image_path, text_prompt, device, image_size=256):
    try:
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(image_path) as img:
            image = img.convert('RGB')
    except Exception as e:
        raise ValueError(f"Cannot load image {image_path}: {e}")
    
    original_size = image.size
    
    transform = get_transforms(image_size, is_train=False)
    image_tensor = transform(image).unsqueeze(0).to(device)
    text_prompts = [text_prompt]
    
    with torch.no_grad():
        logits, _, _ = model(image_tensor, text_prompts)
        probs = torch.sigmoid(logits)
    
    mask = (probs.squeeze().cpu().numpy() > 0.5).astype(np.uint8)
    
    return mask, probs.squeeze().cpu().numpy()

def run_inference(
    checkpoint_path,
    test_image_dir,
    output_dir='outputs',
    dataset_name='ISIC2018',
    image_size=256,
    device='cuda'
):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'masks'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'overlays'), exist_ok=True)
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print(f"Loading model from: {checkpoint_path}")
    model = load_model(checkpoint_path, device)
    print("Model loaded successfully!")
    
    transform = get_transforms(image_size, is_train=False)
    
    image_paths = sorted(glob.glob(os.path.join(test_image_dir, '*.jpg')))
    image_paths.extend(sorted(glob.glob(os.path.join(test_image_dir, '*.png'))))
    
    if not image_paths:
        print(f"No images found in {test_image_dir}")
        return
    
    print(f"Found {len(image_paths)} images for inference")
    print(f"Dataset: {dataset_name}")
    print(f"Text prompt: {get_text_prompt_for_image('', dataset_name)}")
    
    results = []
    skipped = []
    
    for image_path in tqdm(image_paths, desc="Inference"):
        image_name = os.path.basename(image_path)
        text_prompt = get_text_prompt_for_image(image_name, dataset_name)
        
        try:
            mask, prob_map = inference_single_image(
                model, image_path, text_prompt, device, image_size
            )
        except Exception as e:
            print(f"\nWarning: Skipping corrupted image {image_name}: {e}")
            skipped.append(image_name)
            continue
        
        mask_img = Image.fromarray(mask * 255).resize((image_size, image_size))
        mask_path = os.path.join(output_dir, 'masks', image_name.replace('.jpg', '.png'))
        mask_img.save(mask_path)
        
        try:
            original_img = Image.open(image_path).convert('RGB').resize((image_size, image_size))
        except Exception:
            original_img = Image.new('RGB', (image_size, image_size), color=(0, 0, 0))
        
        mask_np = np.array(mask_img)
        red_mask = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        red_mask[mask_np > 128] = [255, 100, 100]
        
        overlay_np = np.array(original_img) // 2 + red_mask // 2
        overlay = Image.fromarray(overlay_np.astype(np.uint8))
        overlay_path = os.path.join(output_dir, 'overlays', image_name.replace('.jpg', '.png'))
        overlay.save(overlay_path)
        
        results.append({
            'image_name': image_name,
            'mask_path': mask_path,
            'overlay_path': overlay_path,
            'mean_prob': float(prob_map.mean()),
            'max_prob': float(prob_map.max()),
            'min_prob': float(prob_map.min())
        })
    
    results_file = os.path.join(output_dir, 'inference_results.csv')
    with open(results_file, 'w') as f:
        f.write('image_name,mask_path,overlay_path,mean_prob,max_prob,min_prob\n')
        for r in results:
            f.write(f"{r['image_name']},{r['mask_path']},{r['overlay_path']},{r['mean_prob']:.4f},{r['max_prob']:.4f},{r['min_prob']:.4f}\n")
    
    print(f"\nInference completed!")
    print(f"Results saved to: {output_dir}")
    print(f"  - Masks: {os.path.join(output_dir, 'masks')}")
    print(f"  - Overlays: {os.path.join(output_dir, 'overlays')}")
    print(f"  - Results CSV: {results_file}")
    
    if skipped:
        print(f"\nWarning: {len(skipped)} images were skipped due to errors:")
        for name in skipped[:5]:
            print(f"  - {name}")
        if len(skipped) > 5:
            print(f"  ... and {len(skipped) - 5} more")
    
    mean_probs = [r['mean_prob'] for r in results]
    print(f"\nStatistics:")
    print(f"  - Successfully processed: {len(results)} images")
    if skipped:
        print(f"  - Skipped (corrupted): {len(skipped)} images")
    if mean_probs:
        print(f"  - Average prediction probability: {np.mean(mean_probs):.4f}")
        print(f"  - Min: {np.min(mean_probs):.4f}, Max: {np.max(mean_probs):.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Text-Guided Medical Image Segmentation Inference')
    parser.add_argument('--checkpoint', type=str, 
                        default='checkpoints/best_model_BUSI_ISIC2018_Kvasir-SEG.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--test_dir', type=str,
                        default='data/ISIC2018/ISIC2018_Task1-2_Test_Input',
                        help='Directory containing test images')
    parser.add_argument('--output_dir', type=str,
                        default='outputs/ISIC2018_test',
                        help='Output directory for results')
    parser.add_argument('--dataset', type=str,
                        default='ISIC2018',
                        choices=['BUSI', 'ISIC2018', 'Kvasir-SEG'],
                        help='Dataset name for text prompt')
    parser.add_argument('--image_size', type=int, default=256, help='Image size')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    run_inference(
        checkpoint_path=args.checkpoint,
        test_image_dir=args.test_dir,
        output_dir=args.output_dir,
        dataset_name=args.dataset,
        image_size=args.image_size,
        device=args.device
    )
