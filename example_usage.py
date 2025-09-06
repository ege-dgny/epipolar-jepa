"""
Example usage script for I-JEPA model
Demonstrates training on a small dataset and visualization
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

from ijepa_model import IJEPAModel, IJEPALoss
from masking import IJEPAMaskCollator
from train_ijepa import IJEPATrainer
from visualize_ijepa import IJEPAVisualizer


def quick_demo():
    """Quick demonstration of I-JEPA with CIFAR-10"""
    
    print("=" * 50)
    print("I-JEPA Quick Demo")
    print("=" * 50)
    
    # Auto-detect device
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print("Using device: CUDA")
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using device: MPS (Apple Silicon)")
    else:
        device = torch.device('cpu')
        print("Using device: CPU")
    
    print(f"Device: {device}")
    
    # 1. Create a small dataset for demonstration
    print("\n1. Loading CIFAR-10 dataset...")
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = datasets.CIFAR10(
        './data',
        train=True,
        download=True,
        transform=transform
    )
    
    val_dataset = datasets.CIFAR10(
        './data',
        train=False,
        download=True,
        transform=transform
    )
    
    # Create small data loaders for demo
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # 2. Initialize I-JEPA model
    print("\n2. Initializing I-JEPA model...")
    model = IJEPAModel(
        encoder_name='vit_base_patch32_224',
        predictor_depth=6,
        predictor_embed_dim=384,
        predictor_mlp_ratio=4.0,
        use_pretrained=True,  # Use pretrained ViT
        freeze_target_encoder=False,
        momentum=0.996
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 3. Setup training components
    print("\n3. Setting up training components...")
    
    # Loss function
    loss_fn = IJEPALoss(loss_type='l2')
    
    # Mask collator
    mask_collator = IJEPAMaskCollator(
        patch_size=32,
        image_size=224,
        mask_ratio=0.75,
        mask_strategy='multi_block',
        num_masks=4,
        min_area=0.15,
        max_area=0.5
    )
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.05,
        betas=(0.9, 0.95)
    )
    
    # 4. Create trainer
    print("\n4. Creating trainer...")
    trainer = IJEPATrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        mask_collator=mask_collator,
        device=device,
        checkpoint_dir='./checkpoints_demo',
        log_wandb=False,
        gradient_clip=1.0
    )
    
    # 5. Train for a few epochs (just for demonstration)
    print("\n5. Training for 3 epochs (demonstration)...")
    print("-" * 50)
    trainer.train(num_epochs=3)
    
    # 6. Visualize predictions
    print("\n6. Visualizing predictions...")
    visualizer = IJEPAVisualizer(model, mask_collator, device)
    
    # Get a sample image
    sample_image, _ = val_dataset[0]
    
    # Create visualization
    vis_array = visualizer.visualize_predictions(
        sample_image,
        save_path='./demo_visualization.png'
    )
    
    print("\nDemo complete! Check 'demo_visualization.png' for results.")
    print("=" * 50)


def test_masking_strategies():
    """Test and visualize different masking strategies"""
    
    print("\n" + "=" * 50)
    print("Testing Masking Strategies")
    print("=" * 50)
    
    # Create a sample image
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor()
    ])
    
    # Load CIFAR-10 for a sample image
    dataset = datasets.CIFAR10(
        './data',
        train=False,
        download=True,
        transform=transform
    )
    
    sample_image, _ = dataset[0]
    sample_batch = sample_image.unsqueeze(0)
    
    strategies = ['random', 'block', 'multi_block']
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    
    for i, strategy in enumerate(strategies):
        print(f"\nTesting {strategy} masking...")
        
        # Create mask collator
        mask_collator = IJEPAMaskCollator(
            patch_size=32,
            image_size=224,
            mask_ratio=0.75,
            mask_strategy=strategy,
            num_masks=4 if strategy == 'multi_block' else 1
        )
        
        # Apply masking
        images, context_mask, target_mask = mask_collator(sample_batch)
        
        # Original image
        img_np = sample_image.permute(1, 2, 0).numpy()
        axes[i, 0].imshow(img_np)
        axes[i, 0].set_title(f'{strategy.title()}: Original')
        axes[i, 0].axis('off')
        
        # Context mask visualization
        context_vis = img_np.copy()
        patch_size = 32
        for idx in range(len(context_mask[0])):
            if not context_mask[0, idx]:  # Masked patch
                row = (idx // 7) * patch_size
                col = (idx % 7) * patch_size
                context_vis[row:row+patch_size, col:col+patch_size] = 0.5
        
        axes[i, 1].imshow(context_vis)
        axes[i, 1].set_title('Context (Visible)')
        axes[i, 1].axis('off')
        
        # Target mask visualization
        target_vis = np.ones_like(img_np) * 0.2
        for idx in range(len(target_mask[0])):
            if target_mask[0, idx]:  # Target patch
                row = (idx // 7) * patch_size
                col = (idx % 7) * patch_size
                target_vis[row:row+patch_size, col:col+patch_size] = img_np[row:row+patch_size, col:col+patch_size]
        
        axes[i, 2].imshow(target_vis)
        axes[i, 2].set_title('Target (To Predict)')
        axes[i, 2].axis('off')
        
        # Statistics
        num_context = context_mask[0].sum().item()
        num_target = target_mask[0].sum().item()
        total_patches = len(context_mask[0])
        
        stats_text = f"Context: {num_context}/{total_patches}\n"
        stats_text += f"Target: {num_target}/{total_patches}\n"
        stats_text += f"Mask Ratio: {num_target/total_patches:.2%}"
        
        axes[i, 3].text(0.1, 0.5, stats_text, fontsize=12, transform=axes[i, 3].transAxes)
        axes[i, 3].set_title('Statistics')
        axes[i, 3].axis('off')
    
    plt.suptitle('I-JEPA Masking Strategies Comparison', fontsize=16)
    plt.tight_layout()
    plt.savefig('./masking_strategies_demo.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nMasking visualization saved to 'masking_strategies_demo.png'")
    print("=" * 50)


def test_model_components():
    """Test individual model components"""
    
    print("\n" + "=" * 50)
    print("Testing Model Components")
    print("=" * 50)
    
    # Auto-detect device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    # Test model initialization
    print("\n1. Testing model initialization...")
    model = IJEPAModel(
        encoder_name='vit_base_patch32_224',
        predictor_depth=4,
        predictor_embed_dim=256,
        use_pretrained=False
    ).to(device)
    print("✓ Model initialized successfully")
    
    # Test forward pass
    print("\n2. Testing forward pass...")
    batch_size = 2
    image_size = 224
    channels = 3
    num_patches = 49  # 7x7 patches for 224x224 image with 32x32 patches
    
    # Create dummy images and masks
    test_images = torch.randn(batch_size, channels, image_size, image_size).to(device)
    context_mask = torch.ones(batch_size, num_patches, dtype=torch.bool).to(device)
    target_mask = torch.zeros(batch_size, num_patches, dtype=torch.bool).to(device)
    
    # Set some patches as target (masked)
    context_mask[:, :20] = False  # First 20 patches are masked
    target_mask[:, :20] = True     # First 20 patches are targets
    
    predicted_embeddings, target_embeddings = model(test_images, context_mask, target_mask)
    
    print(f"✓ Forward pass successful")
    print(f"  - Predicted embeddings shape: {predicted_embeddings.shape}")
    print(f"  - Target embeddings shape: {target_embeddings.shape}")
    
    # Test loss computation
    print("\n3. Testing loss computation...")
    loss_fn = IJEPALoss(loss_type='l2')
    loss = loss_fn(predicted_embeddings, target_embeddings)
    print(f"✓ Loss computed: {loss.item():.4f}")
    
    # Test EMA update
    print("\n4. Testing EMA update...")
    initial_param = model.target_encoder.patch_embed.proj.weight[0, 0, 0, 0].item()
    model.update_target_encoder()
    updated_param = model.target_encoder.patch_embed.proj.weight[0, 0, 0, 0].item()
    
    if model.freeze_target_encoder:
        print(f"✓ Target encoder frozen (no change expected)")
    else:
        print(f"✓ EMA update successful (param changed: {initial_param != updated_param})")
    
    # Test different loss types
    print("\n5. Testing different loss types...")
    loss_types = ['l2', 'l1', 'smooth_l1', 'cosine']
    for loss_type in loss_types:
        loss_fn = IJEPALoss(loss_type=loss_type)
        loss = loss_fn(predicted_embeddings, target_embeddings)
        print(f"  - {loss_type}: {loss.item():.4f}")
    
    print("\n✓ All component tests passed!")
    print("=" * 50)


def main():
    """Main function to run all demonstrations"""
    
    print("\n" + "=" * 60)
    print(" " * 15 + "I-JEPA DEMONSTRATION")
    print("=" * 60)
    
    print("\nThis script demonstrates the I-JEPA implementation with:")
    print("1. Quick training demo on CIFAR-10")
    print("2. Masking strategies visualization")
    print("3. Model component testing")
    
    # Create necessary directories
    Path('./checkpoints_demo').mkdir(exist_ok=True)
    Path('./data').mkdir(exist_ok=True)
    
    # Run demonstrations
    try:
        # Test components first
        test_model_components()
        
        # Test masking strategies
        test_masking_strategies()
        
        # Run quick training demo
        response = input("\nRun quick training demo? (y/n): ")
        if response.lower() == 'y':
            quick_demo()
        
    except Exception as e:
        print(f"\nError during demonstration: {e}")
        print("Please ensure all dependencies are installed:")
        print("pip install -r requirements.txt")
    
    print("\n" + "=" * 60)
    print("Demonstration complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()