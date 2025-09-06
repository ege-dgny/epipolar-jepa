"""
I-JEPA (Image Joint-Embedding Predictive Architecture) Implementation
Using pretrained ViT-B/32 as encoders
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import timm
from typing import Tuple, Optional, List
import numpy as np


class IJEPAModel(nn.Module):
    """
    I-JEPA model with ViT-B/32 encoders
    
    Architecture:
    - Context Encoder: ViT-B/32 (can be pretrained)
    - Target Encoder: ViT-B/32 (can be pretrained)
    - Predictor: Lightweight transformer that predicts target embeddings from context
    """
    
    def __init__(
        self,
        encoder_name: str = 'vit_base_patch32_224',
        predictor_depth: int = 6,
        predictor_num_heads: int = 8,
        predictor_embed_dim: int = 384,
        predictor_mlp_ratio: float = 4.0,
        use_pretrained: bool = True,
        freeze_target_encoder: bool = True,
        momentum: float = 0.996  # for EMA update of target encoder
    ):
        super().__init__()
        
        # Initialize encoders
        self.context_encoder = self._create_encoder(encoder_name, use_pretrained)
        self.target_encoder = self._create_encoder(encoder_name, use_pretrained)
        
        # Get encoder output dimension
        self.encoder_embed_dim = self.context_encoder.embed_dim
        
        # Initialize predictor network
        self.predictor = self._create_predictor(
            input_dim=self.encoder_embed_dim,
            hidden_dim=predictor_embed_dim,
            output_dim=self.encoder_embed_dim,
            depth=predictor_depth,
            num_heads=predictor_num_heads,
            mlp_ratio=predictor_mlp_ratio
        )
        
        # EMA parameters
        self.momentum = momentum
        self.freeze_target_encoder = freeze_target_encoder
        
        # Initialize target encoder with context encoder weights
        self._init_target_encoder()
        
        # Freeze target encoder if specified
        if freeze_target_encoder:
            for param in self.target_encoder.parameters():
                param.requires_grad = False
    
    def _create_encoder(self, encoder_name: str, use_pretrained: bool) -> nn.Module:
        """Create a ViT encoder using timm library"""
        encoder = timm.create_model(
            encoder_name,
            pretrained=use_pretrained,
            num_classes=0,  # Remove classification head
            global_pool='avg'  # Use average pooling
        )
        return encoder
    
    def _create_predictor(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float
    ) -> nn.Module:
        """Create predictor network (lightweight transformer)"""
        predictor = nn.ModuleList([
            # Input projection
            nn.Linear(input_dim, hidden_dim),
            # Transformer blocks
            *[TransformerBlock(
                dim=hidden_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=0.0,
                attn_drop=0.0
            ) for _ in range(depth)],
            # Output projection
            nn.Linear(hidden_dim, output_dim)
        ])
        return nn.Sequential(*predictor)
    
    def _init_target_encoder(self):
        """Initialize target encoder with context encoder weights"""
        for param_c, param_t in zip(
            self.context_encoder.parameters(),
            self.target_encoder.parameters()
        ):
            param_t.data.copy_(param_c.data)
    
    @torch.no_grad()
    def update_target_encoder(self):
        """Update target encoder using exponential moving average (EMA)"""
        if not self.freeze_target_encoder:
            for param_c, param_t in zip(
                self.context_encoder.parameters(),
                self.target_encoder.parameters()
            ):
                param_t.data = param_t.data * self.momentum + param_c.data * (1 - self.momentum)
    
    def forward(
        self,
        images: torch.Tensor,
        context_mask: torch.Tensor,
        target_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of I-JEPA
        
        Args:
            images: Input images [B, C, H, W]
            context_mask: Binary mask for context patches [B, N]
            target_mask: Binary mask for target patches [B, N]
            
        Returns:
            predicted_embeddings: Predicted target embeddings [B, N_target, D]
            target_embeddings: Actual target embeddings [B, N_target, D]
        """
        B, C, H, W = images.shape
        
        # Get patch embeddings from full images using the encoders
        # The ViT encoder will handle the patchification internally
        
        # For context encoder: get all patch embeddings
        context_all_embeddings = self._get_patch_embeddings(self.context_encoder, images)  # [B, N, D]
        
        # For target encoder: get all patch embeddings (no gradients)
        with torch.no_grad():
            target_all_embeddings = self._get_patch_embeddings(self.target_encoder, images)  # [B, N, D]
            target_all_embeddings = target_all_embeddings.detach()
        
        # Extract context and target embeddings based on masks
        context_embeddings = []
        target_embeddings = []
        target_positions = []
        
        for b in range(B):
            # Get context embeddings (visible patches)
            context_idx = context_mask[b].nonzero(as_tuple=True)[0]
            context_emb = context_all_embeddings[b, context_idx]  # [N_context, D]
            context_embeddings.append(context_emb)
            
            # Get target embeddings (masked patches)
            target_idx = target_mask[b].nonzero(as_tuple=True)[0]
            target_emb = target_all_embeddings[b, target_idx]  # [N_target, D]
            target_embeddings.append(target_emb)
            target_positions.append(target_idx)
        
        # Predict target embeddings from context embeddings
        predicted_embeddings = []
        
        for b in range(B):
            # Get context embeddings for this sample
            ctx_emb = context_embeddings[b]  # [N_context, D]
            num_targets = len(target_embeddings[b])
            
            # Predict each target embedding
            preds = []
            for t in range(num_targets):
                # Create position encoding for target position (optional)
                # For now, use mean pooled context
                ctx_pooled = ctx_emb.mean(dim=0, keepdim=True)  # [1, D]
                
                # Predict through predictor network
                pred = self.predictor(ctx_pooled)  # [1, D]
                preds.append(pred)
            
            if preds:
                preds = torch.cat(preds, dim=0)  # [N_target, D]
            else:
                preds = torch.zeros(0, self.encoder_embed_dim).to(images.device)
            
            predicted_embeddings.append(preds)
        
        # Pad to same length for batching
        max_targets = max(len(te) for te in target_embeddings)
        
        padded_predicted = []
        padded_target = []
        
        for pred, tgt in zip(predicted_embeddings, target_embeddings):
            if len(pred) < max_targets:
                pad_size = max_targets - len(pred)
                pred = torch.cat([pred, torch.zeros(pad_size, pred.shape[-1]).to(pred.device)], dim=0)
                tgt = torch.cat([tgt, torch.zeros(pad_size, tgt.shape[-1]).to(tgt.device)], dim=0)
            padded_predicted.append(pred)
            padded_target.append(tgt)
        
        predicted_embeddings = torch.stack(padded_predicted, dim=0)  # [B, N_target, D]
        target_embeddings = torch.stack(padded_target, dim=0)  # [B, N_target, D]
        
        return predicted_embeddings, target_embeddings
    
    def _get_patch_embeddings(self, encoder: nn.Module, images: torch.Tensor) -> torch.Tensor:
        """
        Get patch embeddings from encoder
        
        Args:
            encoder: ViT encoder
            images: Input images [B, C, H, W]
            
        Returns:
            patch_embeddings: Embeddings for all patches [B, N, D]
        """
        # Most ViT models return class token + patch tokens
        # We need to extract just the patch tokens
        
        # Save original forward_head method
        original_forward_head = encoder.forward_head
        
        # Replace forward_head to get patch embeddings instead of pooled output
        encoder.forward_head = lambda x, pre_logits=False: x[:, 1:, :]  # Skip class token
        
        # Get patch embeddings
        patch_embeddings = encoder(images)
        
        # Restore original forward_head
        encoder.forward_head = original_forward_head
        
        return patch_embeddings


class TransformerBlock(nn.Module):
    """Standard transformer block with self-attention and MLP"""
    
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim,
            num_heads,
            dropout=attn_drop,
            batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        # MLP
        x = x + self.mlp(self.norm2(x))
        return x


class IJEPALoss(nn.Module):
    """Loss function for I-JEPA"""
    
    def __init__(self, loss_type: str = 'l2'):
        super().__init__()
        self.loss_type = loss_type
    
    def forward(
        self,
        predicted_embeddings: torch.Tensor,
        target_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute I-JEPA loss
        
        Args:
            predicted_embeddings: [B, N, D]
            target_embeddings: [B, N, D] (should be detached)
        """
        if self.loss_type == 'l2':
            loss = F.mse_loss(predicted_embeddings, target_embeddings)
        elif self.loss_type == 'l1':
            loss = F.l1_loss(predicted_embeddings, target_embeddings)
        elif self.loss_type == 'smooth_l1':
            loss = F.smooth_l1_loss(predicted_embeddings, target_embeddings)
        elif self.loss_type == 'cosine':
            # Cosine similarity loss
            pred_norm = F.normalize(predicted_embeddings, dim=-1)
            target_norm = F.normalize(target_embeddings, dim=-1)
            loss = 2 - 2 * (pred_norm * target_norm).sum(dim=-1).mean()
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        return loss