#!/usr/bin/env python3
"""
Quick I-JEPA Inference Demo
Test the trained model on sample images without needing your own dataset
"""

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from pathlib import Path
import requests
from io import BytesIO

from inference import IJEPAInference


def create_sample_images(save_dir: str = './sample_images') -> list:
    """Create sample images for testing if no images are available"""
    
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)
    
    image_paths = []
    
    # Create synthetic images
    print("Creating sample images for testing...")
    
    # 1. Simple geometric pattern
    img1 = Image.new('RGB', (224, 224), 'white')
    draw = ImageDraw.Draw(img1)
    
    # Draw circles
    for i in range(0, 224, 50):
        for j in range(0, 224, 50):
            draw.ellipse([i, j, i+40, j+40], fill='blue', outline='red', width=2)
    
    path1 = save_dir / 'geometric_pattern.jpg'
    img1.save(path1)
    image_paths.append(path1)
    
    # 2. Gradient pattern
    img2 = Image.new('RGB', (224, 224), 'white')
    pixels = []
    for y in range(224):
        for x in range(224):
            r = int(255 * x / 224)
            g = int(255 * y / 224)
            b = int(255 * (x + y) / (2 * 224))
            pixels.append((r, g, b))
    img2.putdata(pixels)
    
    path2 = save_dir / 'gradient_pattern.jpg'
    img2.save(path2)
    image_paths.append(path2)
    
    # 3. Checkerboard pattern
    img3 = Image.new('RGB', (224, 224), 'white')
    draw = ImageDraw.Draw(img3)
    
    square_size = 28
    for i in range(0, 224, square_size):
        for j in range(0, 224, square_size):
            if (i // square_size + j // square_size) % 2 == 0:
                draw.rectangle([i, j, i+square_size, j+square_size], fill='black')
    
    path3 = save_dir / 'checkerboard_pattern.jpg'
    img3.save(path3)
    image_paths.append(path3)
    
    # 4. Random noise pattern
    img4 = Image.new('RGB', (224, 224))
    pixels = []
    np.random.seed(42)
    for y in range(224):
        for x in range(224):
            r = np.random.randint(0, 256)
            g = np.random.randint(0, 256)
            b = np.random.randint(0, 256)
            pixels.append((r, g, b))
    img4.putdata(pixels)
    
    path4 = save_dir / 'random_noise.jpg'
    img4.save(path4)
    image_paths.append(path4)
    
    print(f"Created {len(image_paths)} sample images in {save_dir}")
    return image_paths


def download_sample_images(save_dir: str = './sample_images') -> list:
    """Download some sample images from the internet"""
    
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)
    
    # URLs for sample images (small, free-to-use images)
    urls = [
        "https://picsum.photos/224/224?random=1",
        "https://picsum.photos/224/224?random=2", 
        "https://picsum.photos/224/224?random=3",
    ]
    
    image_paths = []
    
    print("Downloading sample images...")
    for i, url in enumerate(urls):
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                img = Image.open(BytesIO(response.content)).convert('RGB')
                path = save_dir / f'downloaded_{i+1}.jpg'
                img.save(path)
                image_paths.append(path)
                print(f"✅ Downloaded image {i+1}")
            else:
                print(f"❌ Failed to download image {i+1}")
        except Exception as e:
            print(f"❌ Error downloading image {i+1}: {e}")
    
    return image_paths


def demo_inference_without_model():
    """Demo what inference would look like (without actual trained model)"""
    
    print("\n" + "="*60)
    print(" " * 15 + "I-JEPA INFERENCE DEMO")
    print("="*60)
    
    print("\n📝 What the inference script does:")
    print("1. Loads your trained I-JEPA model")
    print("2. Processes input images with different masking strategies")
    print("3. Predicts embeddings for masked regions")
    print("4. Analyzes prediction quality with cosine similarity")
    print("5. Creates comprehensive visualizations")
    print("6. Generates representation analysis across multiple images")
    
    # Create sample images
    try:
        # Try to download real images first
        image_paths = download_sample_images()
        if not image_paths:
            # Fall back to synthetic images
            image_paths = create_sample_images()
    except:
        # Fall back to synthetic images if download fails
        image_paths = create_sample_images()
    
    print(f"\n📸 Sample images created/downloaded: {len(image_paths)}")
    
    print("\n🔧 Example inference commands:")
    print("\n1. Single image analysis:")
    print("python inference.py \\")
    print("    --model_path ./checkpoints/best_model.pt \\")
    print(f"    --input {image_paths[0]} \\")
    print("    --output_dir ./results")
    
    print("\n2. Batch processing:")
    print("python inference.py \\")
    print("    --model_path ./checkpoints/best_model.pt \\")
    print(f"    --input {image_paths[0].parent} \\")
    print("    --output_dir ./batch_results")
    
    print("\n3. Strategy comparison:")
    print("python inference.py \\")
    print("    --model_path ./checkpoints/best_model.pt \\")
    print(f"    --input {image_paths[0]} \\")
    print("    --compare_strategies \\")
    print("    --output_dir ./comparison")
    
    print("\n📊 Output includes:")
    print("- Prediction quality heatmaps")
    print("- Cosine similarity distributions")
    print("- Loss visualization per patch")
    print("- Representation space analysis (PCA, t-SNE)")
    print("- JSON summary with metrics")
    
    print("\n💡 To use with your own images:")
    print("1. First train a model: python train_ijepa.py [args]")
    print("2. Then run inference on your images")
    print("3. The model will show how well it predicts masked regions")
    print("4. Higher similarity = better semantic understanding")
    
    return image_paths


def demo_with_dummy_model(image_paths: list):
    """Demonstrate inference structure with a dummy model (for visualization)"""
    
    print("\n" + "="*60)
    print("DEMO INFERENCE STRUCTURE (Dummy Model)")
    print("="*60)
    
    print("Note: This uses random values since no trained model is available")
    print("With a real trained model, you would see meaningful patterns!")
    
    # Load an image
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image_pil = Image.open(image_paths[0])
    image_tensor = transform(image_pil)
    
    # Simulate masking and predictions
    from masking import IJEPAMaskCollator
    
    mask_collator = IJEPAMaskCollator(
        patch_size=32,
        image_size=224,
        mask_ratio=0.75,
        mask_strategy='multi_block'
    )
    
    # Apply masking
    images, context_mask, target_mask = mask_collator(
        image_tensor.unsqueeze(0)
    )
    
    # Simulate predictions (random for demo)
    num_targets = target_mask.sum().item()
    dummy_similarities = torch.rand(num_targets) * 0.6 + 0.3  # 0.3-0.9 range
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Original image
    image_np = image_tensor.permute(1, 2, 0).numpy()
    # Denormalize for display
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image_np = image_np * std + mean
    image_np = np.clip(image_np, 0, 1)
    
    axes[0, 0].imshow(image_np)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # Context mask
    axes[0, 1].imshow(image_np)
    patch_size = 32
    patches_per_dim = 7
    for i in range(patches_per_dim):
        for j in range(patches_per_dim):
            idx = i * patches_per_dim + j
            if not context_mask[0, idx]:  # Masked
                rect = plt.Rectangle(
                    (j * patch_size, i * patch_size),
                    patch_size, patch_size,
                    linewidth=2, edgecolor='red', facecolor='gray', alpha=0.5
                )
                axes[0, 1].add_patch(rect)
    axes[0, 1].set_title('Context (Visible) Patches')
    axes[0, 1].axis('off')
    
    # Prediction quality (dummy)
    axes[1, 0].imshow(image_np)
    sim_idx = 0
    for i in range(patches_per_dim):
        for j in range(patches_per_dim):
            idx = i * patches_per_dim + j
            if target_mask[0, idx]:  # Target patch
                sim_score = dummy_similarities[sim_idx].item()
                sim_idx += 1
                
                color = plt.cm.RdYlGn(sim_score)
                rect = plt.Rectangle(
                    (j * patch_size, i * patch_size),
                    patch_size, patch_size,
                    linewidth=1, edgecolor='black', facecolor=color, alpha=0.7
                )
                axes[1, 0].add_patch(rect)
                
                axes[1, 0].text(
                    j * patch_size + patch_size/2,
                    i * patch_size + patch_size/2,
                    f'{sim_score:.2f}',
                    ha='center', va='center', fontsize=8, fontweight='bold',
                    color='white', bbox=dict(boxstyle='round', facecolor='black', alpha=0.5)
                )
    
    axes[1, 0].set_title(f'Prediction Quality (Dummy)\nAvg: {dummy_similarities.mean():.3f}')
    axes[1, 0].axis('off')
    
    # Similarity distribution
    axes[1, 1].hist(dummy_similarities.numpy(), bins=15, edgecolor='black', alpha=0.7)
    axes[1, 1].axvline(dummy_similarities.mean(), color='red', linestyle='--', 
                      label=f'Mean: {dummy_similarities.mean():.3f}')
    axes[1, 1].set_xlabel('Cosine Similarity')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title('Similarity Distribution')
    axes[1, 1].legend()
    
    plt.suptitle('I-JEPA Inference Demo (Dummy Predictions)', fontsize=14)
    plt.tight_layout()
    
    # Save demo visualization
    demo_path = Path('./demo_inference_visualization.png')
    plt.savefig(demo_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\n✅ Demo visualization saved to: {demo_path}")
    print(f"🎯 Average dummy similarity: {dummy_similarities.mean():.3f}")
    print("\nWith a real trained model, you would see:")
    print("- Higher similarities for well-predicted regions")
    print("- Lower similarities for challenging areas")
    print("- Patterns that reflect semantic understanding")


def main():
    print("="*60)
    print(" " * 10 + "I-JEPA INFERENCE DEMONSTRATION")
    print("="*60)
    
    print("\nThis demo shows how to use the I-JEPA inference capabilities.")
    print("Note: You need a trained model to run actual inference!")
    
    # Demo without model
    image_paths = demo_inference_without_model()
    
    # Demo structure with dummy predictions
    print("\n" + "="*60)
    response = input("Show inference structure demo? (y/n): ")
    if response.lower() == 'y':
        demo_with_dummy_model(image_paths)
    
    print("\n" + "="*60)
    print("NEXT STEPS:")
    print("="*60)
    print("1. Train a model: python train_ijepa.py [args]")
    print("2. Run inference: python inference.py --model_path [path] --input [image]")
    print("3. Analyze results in the output directory")
    print("4. Use check_device.py to optimize your setup")
    print("\n📖 See README.md for detailed instructions!")


if __name__ == '__main__':
    main()