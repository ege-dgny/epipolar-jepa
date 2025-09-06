"""
Training script for I-JEPA model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import numpy as np
from tqdm import tqdm
import wandb
import argparse
import os
from pathlib import Path
from typing import Optional, Dict, Any
import json

from ijepa_model import IJEPAModel, IJEPALoss
from masking import IJEPAMaskCollator


def get_device(device_name: Optional[str] = None) -> torch.device:
    """
    Get the appropriate device for training/inference
    
    Args:
        device_name: Specific device name ('cuda', 'mps', 'cpu') or None for auto-detection
        
    Returns:
        torch.device: The device to use
    """
    if device_name is None:
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    
    device = torch.device(device_name)
    
    # Validate the requested device
    if device_name == 'cuda' and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available. Using CPU.")
        return torch.device('cpu')
    elif device_name == 'mps' and not torch.backends.mps.is_available():
        print("Warning: MPS requested but not available. Using CPU.")
        return torch.device('cpu')
    
    return device


class IJEPATrainer:
    """Trainer class for I-JEPA model"""
    
    def __init__(
        self,
        model: IJEPAModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        optimizer: Optional[optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        loss_fn: Optional[nn.Module] = None,
        mask_collator: Optional[IJEPAMaskCollator] = None,
        device: str = 'cuda',
        checkpoint_dir: str = './checkpoints',
        log_wandb: bool = False,
        gradient_clip: float = 1.0
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # MPS-specific optimizations
        if device == 'mps':
            # Enable MPS optimizations
            torch.backends.mps.enable_fallback = True
            print("MPS optimizations enabled with CPU fallback for unsupported operations.")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_wandb = log_wandb
        self.gradient_clip = gradient_clip
        
        # Initialize optimizer if not provided
        if optimizer is None:
            self.optimizer = optim.AdamW(
                model.parameters(),
                lr=1e-4,
                weight_decay=0.05,
                betas=(0.9, 0.95)
            )
        else:
            self.optimizer = optimizer
        
        self.scheduler = scheduler
        
        # Initialize loss function
        if loss_fn is None:
            self.loss_fn = IJEPALoss(loss_type='l2')
        else:
            self.loss_fn = loss_fn
        
        # Initialize mask collator
        if mask_collator is None:
            self.mask_collator = IJEPAMaskCollator(
                patch_size=32,
                image_size=224,
                mask_ratio=0.75,
                mask_strategy='multi_block',
                num_masks=4
            )
        else:
            self.mask_collator = mask_collator
        
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.epoch}')
        for batch_idx, (images, _) in enumerate(pbar):
            images = images.to(self.device)
            
            # Apply masking
            images, context_mask, target_mask = self.mask_collator(images)
            
            # Forward pass
            predicted_embeddings, target_embeddings = self.model(
                images,
                context_mask,
                target_mask
            )
            
            # Compute loss
            loss = self.loss_fn(predicted_embeddings, target_embeddings)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            if self.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
            
            self.optimizer.step()
            
            # Update target encoder (EMA)
            self.model.update_target_encoder()
            
            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': loss.item()})
            
            # Log to wandb
            if self.log_wandb and self.global_step % 10 == 0:
                wandb.log({
                    'train/loss': loss.item(),
                    'train/learning_rate': self.optimizer.param_groups[0]['lr'],
                    'global_step': self.global_step
                })
        
        # Update scheduler
        if self.scheduler is not None:
            self.scheduler.step()
        
        avg_loss = total_loss / num_batches
        return {'train_loss': avg_loss}
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate the model"""
        if self.val_loader is None:
            return {}
        
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        for images, _ in tqdm(self.val_loader, desc='Validation'):
            images = images.to(self.device)
            
            # Apply masking
            images, context_mask, target_mask = self.mask_collator(images)
            
            # Forward pass
            predicted_embeddings, target_embeddings = self.model(
                images,
                context_mask,
                target_mask
            )
            
            # Compute loss
            loss = self.loss_fn(predicted_embeddings, target_embeddings)
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        
        # Log to wandb
        if self.log_wandb:
            wandb.log({
                'val/loss': avg_loss,
                'epoch': self.epoch
            })
        
        return {'val_loss': avg_loss}
    
    def save_checkpoint(self, filename: Optional[str] = None):
        """Save model checkpoint"""
        if filename is None:
            filename = f'checkpoint_epoch_{self.epoch}.pt'
        
        checkpoint_path = self.checkpoint_dir / filename
        
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None
        }
        
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved to {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"Checkpoint loaded from {checkpoint_path}")
        print(f"Resuming from epoch {self.epoch}, global step {self.global_step}")
    
    def train(self, num_epochs: int):
        """Main training loop"""
        for epoch in range(num_epochs):
            self.epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            print(f"Epoch {epoch}: Train Loss = {train_metrics['train_loss']:.4f}")
            
            # Validate
            val_metrics = self.validate()
            if val_metrics:
                print(f"Epoch {epoch}: Val Loss = {val_metrics['val_loss']:.4f}")
                
                # Save best model
                if val_metrics['val_loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['val_loss']
                    self.save_checkpoint('best_model.pt')
            
            # Save periodic checkpoint
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint()


def get_data_loaders(
    data_dir: str = './data',
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    use_imagenet: bool = False
):
    """Create data loaders for training and validation"""
    
    # Define transforms
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    transform_val = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    if use_imagenet:
        # Use ImageNet dataset
        train_dataset = datasets.ImageFolder(
            os.path.join(data_dir, 'train'),
            transform=transform_train
        )
        val_dataset = datasets.ImageFolder(
            os.path.join(data_dir, 'val'),
            transform=transform_val
        )
    else:
        # Use CIFAR-10 as a simpler alternative
        train_dataset = datasets.CIFAR10(
            data_dir,
            train=True,
            download=True,
            transform=transform_train
        )
        val_dataset = datasets.CIFAR10(
            data_dir,
            train=False,
            download=True,
            transform=transform_val
        )
    
    # Check if we can use pin_memory (not supported on MPS)
    use_pin_memory = torch.cuda.is_available()
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory
    )
    
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description='Train I-JEPA model')
    
    # Model arguments
    parser.add_argument('--encoder_name', type=str, default='vit_base_patch32_224',
                        help='Name of the ViT encoder')
    parser.add_argument('--predictor_depth', type=int, default=6,
                        help='Depth of predictor network')
    parser.add_argument('--predictor_embed_dim', type=int, default=384,
                        help='Embedding dimension of predictor')
    parser.add_argument('--use_pretrained', action='store_true',
                        help='Use pretrained ViT encoders')
    parser.add_argument('--momentum', type=float, default=0.996,
                        help='EMA momentum for target encoder')
    
    # Masking arguments
    parser.add_argument('--mask_ratio', type=float, default=0.75,
                        help='Ratio of patches to mask')
    parser.add_argument('--mask_strategy', type=str, default='multi_block',
                        choices=['random', 'block', 'multi_block'],
                        help='Masking strategy')
    parser.add_argument('--num_masks', type=int, default=4,
                        help='Number of mask blocks for multi_block strategy')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=30,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='Weight decay')
    parser.add_argument('--gradient_clip', type=float, default=1.0,
                        help='Gradient clipping value')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='Directory containing training data')
    parser.add_argument('--use_imagenet', action='store_true',
                        help='Use ImageNet dataset instead of CIFAR-10')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loader workers')
    
    # Other arguments
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use for training (auto-detects if not specified)')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--wandb', action='store_true',
                        help='Use Weights & Biases for logging')
    parser.add_argument('--wandb_project', type=str, default='ijepa',
                        help='W&B project name')
    
    args = parser.parse_args()
    
    # Get the appropriate device
    device = get_device(args.device)
    args.device = str(device)
    
    device_names = {
        'cuda': 'CUDA GPU',
        'mps': 'Apple Silicon GPU (MPS)',
        'cpu': 'CPU'
    }
    print(f"Using device: {device_names.get(device.type, device.type)}")
    
    # Initialize wandb if requested
    if args.wandb:
        wandb.init(project=args.wandb_project, config=args)
    
    # Create data loaders
    print("Loading data...")
    train_loader, val_loader = get_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_imagenet=args.use_imagenet
    )
    
    # Create model
    print("Creating model...")
    model = IJEPAModel(
        encoder_name=args.encoder_name,
        predictor_depth=args.predictor_depth,
        predictor_embed_dim=args.predictor_embed_dim,
        use_pretrained=args.use_pretrained,
        momentum=args.momentum
    )
    
    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95)
    )
    
    # Create scheduler (cosine annealing)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.num_epochs,
        eta_min=1e-6
    )
    
    # Create loss function
    loss_fn = IJEPALoss(loss_type='l2')
    
    # Create mask collator
    mask_collator = IJEPAMaskCollator(
        patch_size=32,
        image_size=224,
        mask_ratio=args.mask_ratio,
        mask_strategy=args.mask_strategy,
        num_masks=args.num_masks
    )
    
    # Create trainer
    trainer = IJEPATrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        mask_collator=mask_collator,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        log_wandb=args.wandb,
        gradient_clip=args.gradient_clip
    )
    
    # Resume from checkpoint if provided
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    print("Starting training...")
    trainer.train(args.num_epochs)
    
    print("Training complete!")


if __name__ == '__main__':
    main()