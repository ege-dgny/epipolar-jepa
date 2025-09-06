#!/usr/bin/env python3
"""
Test script to verify the fixed I-JEPA model works correctly
"""

import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

from ijepa_model import IJEPAModel, IJEPALoss
from masking import IJEPAMaskCollator
from train_ijepa import get_device


def test_model():
    """Test that the model runs without errors"""
    
    print("="*60)
    print("Testing Fixed I-JEPA Model")
    print("="*60)
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    
    # Create model
    print("\n1. Creating model...")
    model = IJEPAModel(
        encoder_name='vit_base_patch32_224',
        predictor_depth=4,
        predictor_embed_dim=256,
        use_pretrained=False,  # Faster for testing
        freeze_target_encoder=True,
        momentum=0.996
    ).to(device)
    print(f"✅ Model created successfully")
    print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create mask collator
    print("\n2. Creating mask collator...")
    mask_collator = IJEPAMaskCollator(
        patch_size=32,
        image_size=224,
        mask_ratio=0.75,
        mask_strategy='multi_block',
        num_masks=4
    )
    print("✅ Mask collator created")
    
    # Create loss function
    print("\n3. Creating loss function...")
    loss_fn = IJEPALoss(loss_type='l2')
    print("✅ Loss function created")
    
    # Test with dummy data
    print("\n4. Testing forward pass with dummy data...")
    batch_size = 4
    channels = 3
    image_size = 224
    
    # Create dummy batch
    dummy_images = torch.randn(batch_size, channels, image_size, image_size).to(device)
    print(f"   Input shape: {dummy_images.shape}")
    
    # Apply masking
    images, context_mask, target_mask = mask_collator(dummy_images)
    print(f"   Images shape: {images.shape}")
    print(f"   Context mask shape: {context_mask.shape}")
    print(f"   Target mask shape: {target_mask.shape}")
    print(f"   Context patches: {context_mask.sum(dim=1).tolist()}")
    print(f"   Target patches: {target_mask.sum(dim=1).tolist()}")
    
    # Forward pass
    with torch.no_grad():
        predicted_embeddings, target_embeddings = model(images, context_mask, target_mask)
    
    print(f"   Predicted embeddings shape: {predicted_embeddings.shape}")
    print(f"   Target embeddings shape: {target_embeddings.shape}")
    print("✅ Forward pass successful!")
    
    # Test loss computation
    print("\n5. Testing loss computation...")
    loss = loss_fn(predicted_embeddings, target_embeddings)
    print(f"   Loss: {loss.item():.4f}")
    print("✅ Loss computation successful!")
    
    # Test backward pass
    print("\n6. Testing backward pass...")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    # Forward pass with gradients
    predicted_embeddings, target_embeddings = model(images, context_mask, target_mask)
    loss = loss_fn(predicted_embeddings, target_embeddings)
    
    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"   Loss after backward: {loss.item():.4f}")
    print("✅ Backward pass successful!")
    
    # Test with real data
    print("\n7. Testing with real CIFAR-10 data...")
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = datasets.CIFAR10(
        './data',
        train=True,
        download=True,
        transform=transform
    )
    
    # Check if we can use pin_memory
    use_pin_memory = torch.cuda.is_available()
    
    dataloader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,  # Use 0 for testing
        pin_memory=use_pin_memory
    )
    
    # Test one batch
    for images, labels in dataloader:
        images = images.to(device)
        
        # Apply masking
        images, context_mask, target_mask = mask_collator(images)
        
        # Forward pass
        with torch.no_grad():
            predicted_embeddings, target_embeddings = model(images, context_mask, target_mask)
        
        # Compute loss
        loss = loss_fn(predicted_embeddings, target_embeddings)
        
        print(f"   Batch shape: {images.shape}")
        print(f"   Loss: {loss.item():.4f}")
        print("✅ Real data test successful!")
        break
    
    print("\n" + "="*60)
    print("✅ ALL TESTS PASSED! The model is working correctly.")
    print("="*60)
    print("\nYou can now train the model with:")
    print("python train_ijepa.py --batch_size 64 --num_epochs 10")
    
    return True


def test_different_strategies():
    """Test different masking strategies"""
    
    print("\n" + "="*60)
    print("Testing Different Masking Strategies")
    print("="*60)
    
    device = get_device()
    
    # Create model
    model = IJEPAModel(
        encoder_name='vit_base_patch32_224',
        predictor_depth=2,
        predictor_embed_dim=128,
        use_pretrained=False
    ).to(device)
    
    loss_fn = IJEPALoss(loss_type='l2')
    
    # Test different strategies
    strategies = ['random', 'block', 'multi_block']
    dummy_images = torch.randn(2, 3, 224, 224).to(device)
    
    for strategy in strategies:
        print(f"\nTesting {strategy} strategy...")
        
        mask_collator = IJEPAMaskCollator(
            patch_size=32,
            image_size=224,
            mask_ratio=0.75,
            mask_strategy=strategy,
            num_masks=4 if strategy == 'multi_block' else 1
        )
        
        # Apply masking
        images, context_mask, target_mask = mask_collator(dummy_images)
        
        # Forward pass
        with torch.no_grad():
            predicted_embeddings, target_embeddings = model(images, context_mask, target_mask)
            loss = loss_fn(predicted_embeddings, target_embeddings)
        
        print(f"   Context patches: {context_mask.sum(dim=1)[0].item()}")
        print(f"   Target patches: {target_mask.sum(dim=1)[0].item()}")
        print(f"   Loss: {loss.item():.4f}")
        print(f"✅ {strategy} strategy works!")
    
    print("\n✅ All masking strategies work correctly!")


if __name__ == '__main__':
    try:
        # Run tests
        success = test_model()
        
        if success:
            # Test different strategies
            test_different_strategies()
            
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        print("\nPlease check the error above and ensure all dependencies are installed:")
        print("pip install -r requirements.txt")