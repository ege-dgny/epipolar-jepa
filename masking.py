"""
Masking strategies for I-JEPA
Implements various masking patterns for self-supervised learning
"""

import torch
import numpy as np
from typing import Tuple, List, Optional
import random


class IJEPAMaskCollator:
    """
    Mask collator for I-JEPA training
    Creates context and target patches based on masking strategy
    """
    
    def __init__(
        self,
        patch_size: int = 32,
        image_size: int = 224,
        mask_ratio: float = 0.75,
        mask_strategy: str = 'block',
        min_mask_patches: int = 4,
        max_mask_patches: int = None,
        allow_overlap: bool = False,
        num_masks: int = 4,
        aspect_ratio: Tuple[float, float] = (0.75, 1.5),
        min_area: float = 0.15,
        max_area: float = 0.5
    ):
        """
        Args:
            patch_size: Size of each patch
            image_size: Size of input image
            mask_ratio: Ratio of patches to mask
            mask_strategy: 'random', 'block', or 'multi_block'
            min_mask_patches: Minimum number of patches per mask
            max_mask_patches: Maximum number of patches per mask
            allow_overlap: Whether masks can overlap
            num_masks: Number of mask blocks for multi_block strategy
            aspect_ratio: Range of aspect ratios for block masks
            min_area: Minimum area for block masks (as fraction of image)
            max_area: Maximum area for block masks (as fraction of image)
        """
        self.patch_size = patch_size
        self.image_size = image_size
        self.mask_ratio = mask_ratio
        self.mask_strategy = mask_strategy
        self.min_mask_patches = min_mask_patches
        self.max_mask_patches = max_mask_patches
        self.allow_overlap = allow_overlap
        self.num_masks = num_masks
        self.aspect_ratio = aspect_ratio
        self.min_area = min_area
        self.max_area = max_area
        
        # Calculate number of patches
        self.num_patches_per_dim = image_size // patch_size
        self.num_patches = self.num_patches_per_dim ** 2
        
        if max_mask_patches is None:
            self.max_mask_patches = int(self.num_patches * mask_ratio)
    
    def __call__(
        self,
        batch: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply masking to batch of images
        
        Args:
            batch: [B, C, H, W] tensor of images
            
        Returns:
            images: Original images [B, C, H, W]
            context_mask: Binary mask for context (1 = visible) [B, N]
            target_mask: Binary mask for targets (1 = masked) [B, N]
        """
        B, C, H, W = batch.shape
        device = batch.device
        
        # Generate masks for each image in batch
        context_masks = []
        target_masks = []
        
        for i in range(B):
            if self.mask_strategy == 'random':
                context_mask, target_mask = self._random_masking()
            elif self.mask_strategy == 'block':
                context_mask, target_mask = self._block_masking()
            elif self.mask_strategy == 'multi_block':
                context_mask, target_mask = self._multi_block_masking()
            else:
                raise ValueError(f"Unknown mask strategy: {self.mask_strategy}")
            
            context_masks.append(context_mask)
            target_masks.append(target_mask)
        
        context_masks = torch.stack(context_masks).to(device)  # [B, N]
        target_masks = torch.stack(target_masks).to(device)    # [B, N]
        
        return batch, context_masks, target_masks
    
    def get_patches_from_masks(
        self,
        batch: torch.Tensor,
        context_mask: torch.Tensor,
        target_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract patches based on masks (for visualization purposes)
        
        Args:
            batch: [B, C, H, W] tensor of images
            context_mask: Binary mask for context [B, N]
            target_mask: Binary mask for targets [B, N]
            
        Returns:
            context_patches: Visible patches
            target_patches: Masked patches
        """
        B, C, H, W = batch.shape
        device = batch.device
        
        # Reshape batch into patches
        patches = self._patchify(batch)  # [B, N, C, pH, pW]
        
        # Extract context and target patches
        context_patches = []
        target_patches = []
        
        for i in range(B):
            context_idx = context_mask[i].nonzero(as_tuple=True)[0]
            target_idx = target_mask[i].nonzero(as_tuple=True)[0]
            
            context_patches.append(patches[i, context_idx])
            target_patches.append(patches[i, target_idx])
        
        # Pad to same length for batching
        max_context = max(len(cp) for cp in context_patches) if context_patches else 1
        max_target = max(len(tp) for tp in target_patches) if target_patches else 1
        
        padded_context = []
        padded_target = []
        
        for cp, tp in zip(context_patches, target_patches):
            # Pad context
            if len(cp) < max_context:
                padding = torch.zeros(max_context - len(cp), *cp.shape[1:]).to(device)
                cp = torch.cat([cp, padding], dim=0)
            padded_context.append(cp)
            
            # Pad target
            if len(tp) < max_target:
                padding = torch.zeros(max_target - len(tp), *tp.shape[1:]).to(device)
                tp = torch.cat([tp, padding], dim=0)
            padded_target.append(tp)
        
        context_patches = torch.stack(padded_context) if padded_context else torch.zeros(B, 1, C, self.patch_size, self.patch_size).to(device)
        target_patches = torch.stack(padded_target) if padded_target else torch.zeros(B, 1, C, self.patch_size, self.patch_size).to(device)
        
        return context_patches, target_patches
    
    def _patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        Convert images to patches
        
        Args:
            imgs: [B, C, H, W]
            
        Returns:
            patches: [B, N, C, pH, pW] where N = (H/pH) * (W/pW)
        """
        B, C, H, W = imgs.shape
        pH = pW = self.patch_size
        h = H // pH
        w = W // pW
        
        patches = imgs.reshape(B, C, h, pH, w, pW)
        patches = patches.permute(0, 2, 4, 1, 3, 5)  # [B, h, w, C, pH, pW]
        patches = patches.reshape(B, h * w, C, pH, pW)  # [B, N, C, pH, pW]
        
        return patches
    
    def _random_masking(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Random masking strategy"""
        num_mask = int(self.num_patches * self.mask_ratio)
        
        # Random shuffle
        noise = torch.rand(self.num_patches)
        ids_shuffle = torch.argsort(noise)
        
        # Create masks
        context_mask = torch.ones(self.num_patches, dtype=torch.bool)
        target_mask = torch.zeros(self.num_patches, dtype=torch.bool)
        
        # Set masked positions
        ids_mask = ids_shuffle[:num_mask]
        context_mask[ids_mask] = False
        target_mask[ids_mask] = True
        
        return context_mask, target_mask
    
    def _block_masking(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Block masking strategy - masks a single contiguous block"""
        context_mask = torch.ones(self.num_patches, dtype=torch.bool)
        target_mask = torch.zeros(self.num_patches, dtype=torch.bool)
        
        # Sample block size based on area constraints
        area = random.uniform(self.min_area, self.max_area)
        num_mask_patches = int(self.num_patches * area)
        num_mask_patches = max(self.min_mask_patches, min(num_mask_patches, self.max_mask_patches))
        
        # Sample aspect ratio
        aspect = random.uniform(*self.aspect_ratio)
        
        # Calculate block dimensions in patches
        block_h = int(np.sqrt(num_mask_patches / aspect))
        block_w = int(aspect * block_h)
        
        # Ensure block fits in grid
        block_h = min(block_h, self.num_patches_per_dim)
        block_w = min(block_w, self.num_patches_per_dim)
        
        # Random position for block
        top = random.randint(0, self.num_patches_per_dim - block_h)
        left = random.randint(0, self.num_patches_per_dim - block_w)
        
        # Create mask
        for i in range(top, top + block_h):
            for j in range(left, left + block_w):
                idx = i * self.num_patches_per_dim + j
                context_mask[idx] = False
                target_mask[idx] = True
        
        return context_mask, target_mask
    
    def _multi_block_masking(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Multi-block masking strategy - masks multiple contiguous blocks"""
        context_mask = torch.ones(self.num_patches, dtype=torch.bool)
        target_mask = torch.zeros(self.num_patches, dtype=torch.bool)
        
        # Track masked positions to avoid overlap if needed
        masked_positions = set()
        
        for _ in range(self.num_masks):
            # Sample block size
            area = random.uniform(self.min_area / self.num_masks, self.max_area / self.num_masks)
            num_mask_patches = int(self.num_patches * area)
            num_mask_patches = max(self.min_mask_patches, min(num_mask_patches, self.max_mask_patches // self.num_masks))
            
            # Sample aspect ratio
            aspect = random.uniform(*self.aspect_ratio)
            
            # Calculate block dimensions
            block_h = int(np.sqrt(num_mask_patches / aspect))
            block_w = int(aspect * block_h)
            
            # Ensure block fits
            block_h = min(block_h, self.num_patches_per_dim)
            block_w = min(block_w, self.num_patches_per_dim)
            
            # Try to find non-overlapping position
            max_attempts = 50
            for attempt in range(max_attempts):
                top = random.randint(0, self.num_patches_per_dim - block_h)
                left = random.randint(0, self.num_patches_per_dim - block_w)
                
                # Check for overlap
                if not self.allow_overlap:
                    positions = set()
                    for i in range(top, top + block_h):
                        for j in range(left, left + block_w):
                            idx = i * self.num_patches_per_dim + j
                            positions.add(idx)
                    
                    if not positions.intersection(masked_positions):
                        # No overlap, use this position
                        masked_positions.update(positions)
                        for idx in positions:
                            context_mask[idx] = False
                            target_mask[idx] = True
                        break
                else:
                    # Allow overlap
                    for i in range(top, top + block_h):
                        for j in range(left, left + block_w):
                            idx = i * self.num_patches_per_dim + j
                            context_mask[idx] = False
                            target_mask[idx] = True
                    break
        
        return context_mask, target_mask


def visualize_masks(
    image: torch.Tensor,
    context_mask: torch.Tensor,
    target_mask: torch.Tensor,
    patch_size: int = 32
) -> np.ndarray:
    """
    Visualize masking pattern on image
    
    Args:
        image: [C, H, W] tensor
        context_mask: [N] binary mask for context
        target_mask: [N] binary mask for targets
        patch_size: Size of patches
        
    Returns:
        visualization: [H, W, 3] numpy array
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    
    C, H, W = image.shape
    num_patches_h = H // patch_size
    num_patches_w = W // patch_size
    
    # Convert image to numpy
    if image.dim() == 3:
        img_np = image.permute(1, 2, 0).cpu().numpy()
    else:
        img_np = image.cpu().numpy()
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(img_np)
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    # Context (visible) patches
    axes[1].imshow(img_np)
    axes[1].set_title('Context (Visible)')
    for i in range(num_patches_h):
        for j in range(num_patches_w):
            idx = i * num_patches_w + j
            if not context_mask[idx]:  # Masked patch
                rect = patches.Rectangle(
                    (j * patch_size, i * patch_size),
                    patch_size, patch_size,
                    linewidth=1, edgecolor='r', facecolor='gray', alpha=0.7
                )
                axes[1].add_patch(rect)
    axes[1].axis('off')
    
    # Target (masked) patches
    axes[2].imshow(img_np)
    axes[2].set_title('Target (To Predict)')
    for i in range(num_patches_h):
        for j in range(num_patches_w):
            idx = i * num_patches_w + j
            if target_mask[idx]:  # Target patch
                rect = patches.Rectangle(
                    (j * patch_size, i * patch_size),
                    patch_size, patch_size,
                    linewidth=2, edgecolor='g', facecolor='none'
                )
                axes[2].add_patch(rect)
    axes[2].axis('off')
    
    plt.tight_layout()
    
    # Convert to numpy array
    fig.canvas.draw()
    vis_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    vis_array = vis_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close()
    
    return vis_array