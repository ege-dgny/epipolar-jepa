"""
Visualization and inference utilities for I-JEPA
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from typing import Optional, Tuple, List
import argparse
from pathlib import Path

from ijepa_model import IJEPAModel
from masking import IJEPAMaskCollator
from torchvision import transforms


class IJEPAVisualizer:
    """Visualization utilities for I-JEPA model"""
    
    def __init__(
        self,
        model: IJEPAModel,
        mask_collator: IJEPAMaskCollator,
        device: str = 'cuda'
    ):
        self.model = model.to(device)
        self.mask_collator = mask_collator
        self.device = device
        self.model.eval()
    
    @torch.no_grad()
    def visualize_predictions(
        self,
        image: torch.Tensor,
        save_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Visualize I-JEPA predictions on an image
        
        Args:
            image: [C, H, W] tensor (normalized)
            save_path: Optional path to save visualization
            
        Returns:
            visualization: numpy array of the visualization
        """
        # Add batch dimension
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        
        # Apply masking
        images, context_mask, target_mask = self.mask_collator(image)
        
        # Get predictions
        predicted_embeddings, target_embeddings = self.model(
            images,
            context_mask,
            target_mask
        )
        
        # Calculate similarity between predicted and target embeddings
        similarities = F.cosine_similarity(
            predicted_embeddings[0],  # Remove batch dim
            target_embeddings[0],
            dim=-1
        )
        
        # Create visualization
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Denormalize image for visualization
        image_vis = self._denormalize(image[0])
        
        # 1. Original image
        axes[0, 0].imshow(image_vis)
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # 2. Context (visible) patches
        axes[0, 1].imshow(image_vis)
        axes[0, 1].set_title('Context Patches (Visible)')
        self._overlay_mask(axes[0, 1], context_mask[0], 'context')
        axes[0, 1].axis('off')
        
        # 3. Target patches
        axes[0, 2].imshow(image_vis)
        axes[0, 2].set_title('Target Patches (To Predict)')
        self._overlay_mask(axes[0, 2], target_mask[0], 'target')
        axes[0, 2].axis('off')
        
        # 4. Prediction quality heatmap
        axes[1, 0].imshow(image_vis)
        axes[1, 0].set_title('Prediction Quality')
        self._overlay_similarity(axes[1, 0], target_mask[0], similarities)
        axes[1, 0].axis('off')
        
        # 5. Embedding similarity distribution
        axes[1, 1].hist(similarities.cpu().numpy(), bins=30, edgecolor='black')
        axes[1, 1].set_title(f'Cosine Similarity Distribution\nMean: {similarities.mean():.3f}')
        axes[1, 1].set_xlabel('Cosine Similarity')
        axes[1, 1].set_ylabel('Count')
        
        # 6. Loss visualization
        loss = F.mse_loss(predicted_embeddings[0], target_embeddings[0], reduction='none')
        loss_per_patch = loss.mean(dim=-1)
        
        axes[1, 2].imshow(image_vis)
        axes[1, 2].set_title('Loss per Patch')
        self._overlay_loss(axes[1, 2], target_mask[0], loss_per_patch)
        axes[1, 2].axis('off')
        
        plt.suptitle('I-JEPA Prediction Visualization', fontsize=16)
        plt.tight_layout()
        
        # Save if path provided
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        # Convert to numpy array
        fig.canvas.draw()
        vis_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        vis_array = vis_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        
        plt.show()
        
        return vis_array
    
    def _denormalize(self, image: torch.Tensor) -> np.ndarray:
        """Denormalize image tensor for visualization"""
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(image.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(image.device)
        
        image = image * std + mean
        image = torch.clamp(image, 0, 1)
        
        # Convert to numpy
        image_np = image.permute(1, 2, 0).cpu().numpy()
        return image_np
    
    def _overlay_mask(self, ax, mask: torch.Tensor, mask_type: str):
        """Overlay mask visualization on axis"""
        patch_size = self.mask_collator.patch_size
        num_patches_per_dim = self.mask_collator.num_patches_per_dim
        
        for i in range(num_patches_per_dim):
            for j in range(num_patches_per_dim):
                idx = i * num_patches_per_dim + j
                
                if mask_type == 'context' and not mask[idx]:
                    # Masked (not visible) in context
                    rect = patches.Rectangle(
                        (j * patch_size, i * patch_size),
                        patch_size, patch_size,
                        linewidth=1, edgecolor='red',
                        facecolor='gray', alpha=0.5
                    )
                    ax.add_patch(rect)
                elif mask_type == 'target' and mask[idx]:
                    # Target patch to predict
                    rect = patches.Rectangle(
                        (j * patch_size, i * patch_size),
                        patch_size, patch_size,
                        linewidth=2, edgecolor='green',
                        facecolor='none'
                    )
                    ax.add_patch(rect)
    
    def _overlay_similarity(self, ax, mask: torch.Tensor, similarities: torch.Tensor):
        """Overlay similarity scores on target patches"""
        patch_size = self.mask_collator.patch_size
        num_patches_per_dim = self.mask_collator.num_patches_per_dim
        
        sim_idx = 0
        for i in range(num_patches_per_dim):
            for j in range(num_patches_per_dim):
                idx = i * num_patches_per_dim + j
                
                if mask[idx]:  # Target patch
                    sim_score = similarities[sim_idx].item()
                    sim_idx += 1
                    
                    # Color based on similarity (green=good, red=bad)
                    color = plt.cm.RdYlGn(sim_score)
                    
                    rect = patches.Rectangle(
                        (j * patch_size, i * patch_size),
                        patch_size, patch_size,
                        linewidth=2, edgecolor='black',
                        facecolor=color, alpha=0.6
                    )
                    ax.add_patch(rect)
                    
                    # Add text with similarity score
                    ax.text(
                        j * patch_size + patch_size/2,
                        i * patch_size + patch_size/2,
                        f'{sim_score:.2f}',
                        ha='center', va='center',
                        fontsize=8, fontweight='bold',
                        color='white', 
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.5)
                    )
    
    def _overlay_loss(self, ax, mask: torch.Tensor, losses: torch.Tensor):
        """Overlay loss values on target patches"""
        patch_size = self.mask_collator.patch_size
        num_patches_per_dim = self.mask_collator.num_patches_per_dim
        
        # Normalize losses for visualization
        if losses.numel() > 0:
            losses_norm = (losses - losses.min()) / (losses.max() - losses.min() + 1e-8)
        else:
            losses_norm = losses
        
        loss_idx = 0
        for i in range(num_patches_per_dim):
            for j in range(num_patches_per_dim):
                idx = i * num_patches_per_dim + j
                
                if mask[idx]:  # Target patch
                    loss_val = losses_norm[loss_idx].item()
                    loss_idx += 1
                    
                    # Color based on loss (blue=low, red=high)
                    color = plt.cm.coolwarm(loss_val)
                    
                    rect = patches.Rectangle(
                        (j * patch_size, i * patch_size),
                        patch_size, patch_size,
                        linewidth=2, edgecolor='black',
                        facecolor=color, alpha=0.6
                    )
                    ax.add_patch(rect)


def inference_example(
    model_path: str,
    image_path: str,
    save_dir: str = './visualizations',
    device: str = 'cuda'
):
    """
    Run inference on a single image
    
    Args:
        model_path: Path to trained model checkpoint
        image_path: Path to input image
        save_dir: Directory to save visualizations
        device: Device to use for inference
    """
    # Create save directory
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print("Loading model...")
    model = IJEPAModel(
        encoder_name='vit_base_patch32_224',
        predictor_depth=6,
        predictor_embed_dim=384,
        use_pretrained=False  # We're loading our trained weights
    )
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Create mask collator
    mask_collator = IJEPAMaskCollator(
        patch_size=32,
        image_size=224,
        mask_ratio=0.75,
        mask_strategy='multi_block',
        num_masks=4
    )
    
    # Create visualizer
    visualizer = IJEPAVisualizer(model, mask_collator, device)
    
    # Load and preprocess image
    print("Loading image...")
    image = Image.open(image_path).convert('RGB')
    
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image_tensor = transform(image)
    
    # Run visualization
    print("Generating visualization...")
    save_path = save_dir / f"ijepa_vis_{Path(image_path).stem}.png"
    visualizer.visualize_predictions(image_tensor, save_path=str(save_path))
    
    print(f"Visualization saved to {save_path}")


def compare_masking_strategies(
    image_path: str,
    save_dir: str = './masking_comparison'
):
    """Compare different masking strategies visually"""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Load image
    image = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor()
    ])
    image_tensor = transform(image)
    
    # Different masking strategies
    strategies = ['random', 'block', 'multi_block']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for idx, strategy in enumerate(strategies):
        mask_collator = IJEPAMaskCollator(
            patch_size=32,
            image_size=224,
            mask_ratio=0.75,
            mask_strategy=strategy,
            num_masks=4 if strategy == 'multi_block' else 1
        )
        
        # Apply masking
        context_patches, target_patches, context_mask, target_mask = mask_collator(
            image_tensor.unsqueeze(0)
        )
        
        # Visualize
        image_np = image_tensor.permute(1, 2, 0).numpy()
        axes[idx].imshow(image_np)
        axes[idx].set_title(f'{strategy.replace("_", " ").title()} Masking')
        
        # Overlay mask
        patch_size = 32
        num_patches_per_dim = 7  # 224 / 32
        
        for i in range(num_patches_per_dim):
            for j in range(num_patches_per_dim):
                patch_idx = i * num_patches_per_dim + j
                
                if target_mask[0, patch_idx]:  # Masked patch
                    rect = patches.Rectangle(
                        (j * patch_size, i * patch_size),
                        patch_size, patch_size,
                        linewidth=2, edgecolor='red',
                        facecolor='red', alpha=0.3
                    )
                    axes[idx].add_patch(rect)
        
        axes[idx].axis('off')
    
    plt.suptitle('I-JEPA Masking Strategies Comparison', fontsize=16)
    plt.tight_layout()
    
    save_path = save_dir / 'masking_strategies.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"Comparison saved to {save_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize I-JEPA predictions')
    parser.add_argument('--mode', type=str, default='inference',
                        choices=['inference', 'compare_masks'],
                        help='Visualization mode')
    parser.add_argument('--model_path', type=str, default='./checkpoints/best_model.pt',
                        help='Path to trained model checkpoint')
    parser.add_argument('--image_path', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--save_dir', type=str, default='./visualizations',
                        help='Directory to save visualizations')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (auto-detects if not specified)')
    
    args = parser.parse_args()
    
    # Auto-detect device if not specified
    if args.device is None:
        if torch.cuda.is_available():
            args.device = 'cuda'
        elif torch.backends.mps.is_available():
            args.device = 'mps'
        else:
            args.device = 'cpu'
    
    # Validate device
    if args.device == 'mps' and not torch.backends.mps.is_available():
        print("Warning: MPS not available. Falling back to CPU.")
        args.device = 'cpu'
    elif args.device == 'cuda' and not torch.cuda.is_available():
        print("Warning: CUDA not available. Falling back to CPU.")
        args.device = 'cpu'
    
    print(f"Using device: {args.device}")
    
    if args.mode == 'inference':
        inference_example(
            args.model_path,
            args.image_path,
            args.save_dir,
            args.device
        )
    elif args.mode == 'compare_masks':
        compare_masking_strategies(
            args.image_path,
            args.save_dir
        )