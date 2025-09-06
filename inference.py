"""
I-JEPA Inference Script
Test the trained model on unseen images and analyze learned representations
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import argparse
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional
from torchvision import transforms
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import cv2

from ijepa_model import IJEPAModel, IJEPALoss
from masking import IJEPAMaskCollator, visualize_masks
from train_ijepa import get_device


class IJEPAInference:
    """I-JEPA inference and analysis class"""
    
    def __init__(
        self,
        model_path: str,
        device: str = None,
        image_size: int = 224,
        patch_size: int = 32
    ):
        self.device = get_device(device)
        self.image_size = image_size
        self.patch_size = patch_size
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.eval()
        
        # Create mask collator
        self.mask_collator = IJEPAMaskCollator(
            patch_size=patch_size,
            image_size=image_size,
            mask_ratio=0.75,
            mask_strategy='multi_block',
            num_masks=4
        )
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        print(f"I-JEPA inference ready on {self.device}")
    
    def _load_model(self, model_path: str) -> IJEPAModel:
        """Load trained model from checkpoint"""
        print(f"Loading model from {model_path}...")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Create model with same architecture
        model = IJEPAModel(
            encoder_name='vit_base_patch32_224',
            predictor_depth=6,
            predictor_embed_dim=384,
            use_pretrained=False  # We're loading trained weights
        )
        
        # Load state dict
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(self.device)
        print("✅ Model loaded successfully")
        return model
    
    def load_image(self, image_path: str) -> Tuple[torch.Tensor, Image.Image]:
        """Load and preprocess image"""
        # Load original image
        image_pil = Image.open(image_path).convert('RGB')
        
        # Preprocess for model
        image_tensor = self.transform(image_pil)
        
        return image_tensor, image_pil
    
    @torch.no_grad()
    def predict_masked_regions(
        self, 
        image: torch.Tensor,
        mask_strategy: str = 'multi_block',
        num_predictions: int = 1
    ) -> Dict:
        """
        Predict masked regions of an image
        
        Args:
            image: Input image tensor [C, H, W]
            mask_strategy: Masking strategy to use
            num_predictions: Number of different masking patterns to try
            
        Returns:
            Dictionary with predictions and analysis
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        results = []
        
        # Create mask collator for this strategy
        mask_collator = IJEPAMaskCollator(
            patch_size=self.patch_size,
            image_size=self.image_size,
            mask_ratio=0.75,
            mask_strategy=mask_strategy,
            num_masks=4
        )
        
        for i in range(num_predictions):
            # Apply masking
            images, context_mask, target_mask = mask_collator(image)
            
            # Get predictions
            predicted_embeddings, target_embeddings = self.model(
                images, context_mask, target_mask
            )
            
            # Calculate metrics
            cosine_sim = F.cosine_similarity(
                predicted_embeddings[0], target_embeddings[0], dim=-1
            )
            mse_loss = F.mse_loss(
                predicted_embeddings[0], target_embeddings[0], reduction='none'
            ).mean(dim=-1)
            
            results.append({
                'context_mask': context_mask[0],
                'target_mask': target_mask[0],
                'predicted_embeddings': predicted_embeddings[0],
                'target_embeddings': target_embeddings[0],
                'cosine_similarity': cosine_sim,
                'mse_loss': mse_loss,
                'mean_similarity': cosine_sim.mean().item(),
                'mean_loss': mse_loss.mean().item()
            })
        
        return {
            'image': image[0],
            'predictions': results,
            'strategy': mask_strategy,
            'summary': {
                'avg_similarity': np.mean([r['mean_similarity'] for r in results]),
                'avg_loss': np.mean([r['mean_loss'] for r in results]),
                'std_similarity': np.std([r['mean_similarity'] for r in results]),
                'std_loss': np.std([r['mean_loss'] for r in results])
            }
        }
    
    @torch.no_grad()
    def extract_representations(self, image: torch.Tensor) -> Dict:
        """Extract full image representations from both encoders"""
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        
        # Get patches without masking
        patches = self._patchify(image)  # [B, N, C, pH, pW]
        B, N, C, pH, pW = patches.shape
        
        # Reshape for encoder
        patches_flat = patches.reshape(B * N, C, pH, pW)
        
        # Get embeddings from both encoders
        context_embeddings = self.model.context_encoder(patches_flat)
        target_embeddings = self.model.target_encoder(patches_flat)
        
        # Reshape back
        context_embeddings = context_embeddings.reshape(B, N, -1)
        target_embeddings = target_embeddings.reshape(B, N, -1)
        
        return {
            'context_embeddings': context_embeddings[0],  # [N, D]
            'target_embeddings': target_embeddings[0],   # [N, D]
            'patches': patches[0],  # [N, C, pH, pW]
            'num_patches': N
        }
    
    def _patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """Convert images to patches"""
        B, C, H, W = imgs.shape
        pH = pW = self.patch_size
        h = H // pH
        w = W // pW
        
        patches = imgs.reshape(B, C, h, pH, w, pW)
        patches = patches.permute(0, 2, 4, 1, 3, 5)
        patches = patches.reshape(B, h * w, C, pH, pW)
        
        return patches
    
    def compare_strategies(
        self, 
        image: torch.Tensor,
        strategies: List[str] = ['random', 'block', 'multi_block']
    ) -> Dict:
        """Compare different masking strategies"""
        results = {}
        
        for strategy in strategies:
            print(f"Testing {strategy} strategy...")
            result = self.predict_masked_regions(
                image, mask_strategy=strategy, num_predictions=3
            )
            results[strategy] = result
        
        return results
    
    def visualize_prediction_quality(
        self, 
        image: torch.Tensor, 
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create comprehensive visualization of prediction quality"""
        # Get predictions
        result = self.predict_masked_regions(image, num_predictions=1)
        pred = result['predictions'][0]
        
        # Create figure
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Denormalize image
        image_vis = self._denormalize(image)
        
        # 1. Original image
        axes[0, 0].imshow(image_vis)
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # 2. Context mask
        axes[0, 1].imshow(image_vis)
        self._overlay_patches(axes[0, 1], pred['context_mask'], pred['target_mask'], 'context')
        axes[0, 1].set_title('Context (Visible) Patches')
        axes[0, 1].axis('off')
        
        # 3. Target mask
        axes[0, 2].imshow(image_vis)
        self._overlay_patches(axes[0, 2], pred['context_mask'], pred['target_mask'], 'target')
        axes[0, 2].set_title('Target (Predicted) Patches')
        axes[0, 2].axis('off')
        
        # 4. Similarity heatmap
        axes[1, 0].imshow(image_vis)
        self._overlay_similarity_map(axes[1, 0], pred['target_mask'], pred['cosine_similarity'])
        axes[1, 0].set_title(f"Prediction Quality\n(Avg: {pred['mean_similarity']:.3f})")
        axes[1, 0].axis('off')
        
        # 5. Similarity distribution
        similarities = pred['cosine_similarity'].cpu().numpy()
        axes[1, 1].hist(similarities, bins=20, edgecolor='black', alpha=0.7)
        axes[1, 1].axvline(similarities.mean(), color='red', linestyle='--', 
                          label=f'Mean: {similarities.mean():.3f}')
        axes[1, 1].set_xlabel('Cosine Similarity')
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].set_title('Similarity Distribution')
        axes[1, 1].legend()
        
        # 6. Loss heatmap
        axes[1, 2].imshow(image_vis)
        self._overlay_loss_map(axes[1, 2], pred['target_mask'], pred['mse_loss'])
        axes[1, 2].set_title(f"Prediction Loss\n(MSE: {pred['mean_loss']:.4f})")
        axes[1, 2].axis('off')
        
        plt.suptitle('I-JEPA Prediction Analysis', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        return fig
    
    def analyze_representations(
        self, 
        images: List[torch.Tensor],
        labels: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ) -> Dict:
        """Analyze and visualize learned representations across multiple images"""
        print("Extracting representations...")
        
        all_context_emb = []
        all_target_emb = []
        all_labels = []
        
        for i, image in enumerate(images):
            repr_data = self.extract_representations(image)
            
            # Average embeddings across patches for each image
            ctx_emb = repr_data['context_embeddings'].mean(dim=0)  # [D]
            tgt_emb = repr_data['target_embeddings'].mean(dim=0)   # [D]
            
            all_context_emb.append(ctx_emb.cpu().numpy())
            all_target_emb.append(tgt_emb.cpu().numpy())
            
            label = labels[i] if labels else f"Image_{i}"
            all_labels.append(label)
        
        # Convert to numpy arrays
        context_emb = np.stack(all_context_emb)  # [N, D]
        target_emb = np.stack(all_target_emb)    # [N, D]
        
        # Dimensionality reduction
        print("Computing dimensionality reduction...")
        
        # PCA
        pca = PCA(n_components=2)
        context_pca = pca.fit_transform(context_emb)
        target_pca = pca.transform(target_emb)
        
        # t-SNE (if we have enough samples)
        if len(images) >= 5:
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(images)-1))
            context_tsne = tsne.fit_transform(context_emb)
            target_tsne = tsne.fit_transform(target_emb)
        else:
            context_tsne = target_tsne = None
        
        # Create visualization
        fig, axes = plt.subplots(1, 2 if context_tsne is None else 4, figsize=(15, 4))
        if context_tsne is None:
            axes = [axes[0], axes[1]]
        
        # PCA plots
        axes[0].scatter(context_pca[:, 0], context_pca[:, 1], alpha=0.7, label='Context')
        axes[0].set_title('Context Embeddings (PCA)')
        axes[0].set_xlabel('PC1')
        axes[0].set_ylabel('PC2')
        for i, label in enumerate(all_labels):
            axes[0].annotate(label, (context_pca[i, 0], context_pca[i, 1]))
        
        axes[1].scatter(target_pca[:, 0], target_pca[:, 1], alpha=0.7, label='Target', color='orange')
        axes[1].set_title('Target Embeddings (PCA)')
        axes[1].set_xlabel('PC1')
        axes[1].set_ylabel('PC2')
        for i, label in enumerate(all_labels):
            axes[1].annotate(label, (target_pca[i, 0], target_pca[i, 1]))
        
        # t-SNE plots (if available)
        if context_tsne is not None:
            axes[2].scatter(context_tsne[:, 0], context_tsne[:, 1], alpha=0.7, label='Context')
            axes[2].set_title('Context Embeddings (t-SNE)')
            for i, label in enumerate(all_labels):
                axes[2].annotate(label, (context_tsne[i, 0], context_tsne[i, 1]))
            
            axes[3].scatter(target_tsne[:, 0], target_tsne[:, 1], alpha=0.7, label='Target', color='orange')
            axes[3].set_title('Target Embeddings (t-SNE)')
            for i, label in enumerate(all_labels):
                axes[3].annotate(label, (target_tsne[i, 0], target_tsne[i, 1]))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Representation analysis saved to {save_path}")
        
        return {
            'context_embeddings': context_emb,
            'target_embeddings': target_emb,
            'labels': all_labels,
            'pca_context': context_pca,
            'pca_target': target_pca,
            'tsne_context': context_tsne,
            'tsne_target': target_tsne,
            'pca_explained_variance': pca.explained_variance_ratio_
        }
    
    def _denormalize(self, image: torch.Tensor) -> np.ndarray:
        """Denormalize image for visualization"""
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        
        image = image * std + mean
        image = torch.clamp(image, 0, 1)
        return image.permute(1, 2, 0).numpy()
    
    def _overlay_patches(self, ax, context_mask, target_mask, mode):
        """Overlay patch visualization"""
        patch_size = self.patch_size
        patches_per_dim = self.image_size // patch_size
        
        for i in range(patches_per_dim):
            for j in range(patches_per_dim):
                idx = i * patches_per_dim + j
                
                if mode == 'context' and not context_mask[idx]:
                    # Masked patch in context
                    rect = plt.Rectangle(
                        (j * patch_size, i * patch_size),
                        patch_size, patch_size,
                        linewidth=2, edgecolor='red', facecolor='gray', alpha=0.5
                    )
                    ax.add_patch(rect)
                elif mode == 'target' and target_mask[idx]:
                    # Target patch
                    rect = plt.Rectangle(
                        (j * patch_size, i * patch_size),
                        patch_size, patch_size,
                        linewidth=2, edgecolor='green', facecolor='none'
                    )
                    ax.add_patch(rect)
    
    def _overlay_similarity_map(self, ax, target_mask, similarities):
        """Overlay similarity scores"""
        patch_size = self.patch_size
        patches_per_dim = self.image_size // patch_size
        
        sim_idx = 0
        for i in range(patches_per_dim):
            for j in range(patches_per_dim):
                idx = i * patches_per_dim + j
                
                if target_mask[idx]:
                    sim_score = similarities[sim_idx].item()
                    sim_idx += 1
                    
                    color = plt.cm.RdYlGn(sim_score)
                    rect = plt.Rectangle(
                        (j * patch_size, i * patch_size),
                        patch_size, patch_size,
                        linewidth=1, edgecolor='black', facecolor=color, alpha=0.7
                    )
                    ax.add_patch(rect)
                    
                    # Add score text
                    ax.text(
                        j * patch_size + patch_size/2,
                        i * patch_size + patch_size/2,
                        f'{sim_score:.2f}',
                        ha='center', va='center',
                        fontsize=8, fontweight='bold', color='white',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.5)
                    )
    
    def _overlay_loss_map(self, ax, target_mask, losses):
        """Overlay loss values"""
        patch_size = self.patch_size
        patches_per_dim = self.image_size // patch_size
        
        # Normalize losses for color mapping
        if losses.numel() > 0:
            loss_norm = (losses - losses.min()) / (losses.max() - losses.min() + 1e-8)
        else:
            loss_norm = losses
        
        loss_idx = 0
        for i in range(patches_per_dim):
            for j in range(patches_per_dim):
                idx = i * patches_per_dim + j
                
                if target_mask[idx]:
                    loss_val = loss_norm[loss_idx].item()
                    loss_idx += 1
                    
                    color = plt.cm.coolwarm(1 - loss_val)  # Invert so low loss = good = green
                    rect = plt.Rectangle(
                        (j * patch_size, i * patch_size),
                        patch_size, patch_size,
                        linewidth=1, edgecolor='black', facecolor=color, alpha=0.7
                    )
                    ax.add_patch(rect)


def batch_inference(
    model_path: str,
    image_dir: str,
    output_dir: str = './inference_results',
    device: str = None,
    max_images: int = 10
):
    """Run inference on a batch of images"""
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize inference engine
    inference = IJEPAInference(model_path, device)
    
    # Find images
    image_dir = Path(image_dir)
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    image_paths = [
        p for p in image_dir.glob('*') 
        if p.suffix.lower() in image_extensions
    ][:max_images]
    
    if not image_paths:
        print(f"No images found in {image_dir}")
        return
    
    print(f"Found {len(image_paths)} images")
    
    # Process each image
    results = []
    images = []
    labels = []
    
    for i, img_path in enumerate(image_paths):
        print(f"Processing {img_path.name}...")
        
        try:
            # Load image
            image_tensor, image_pil = inference.load_image(str(img_path))
            images.append(image_tensor)
            labels.append(img_path.stem)
            
            # Single image analysis
            result = inference.predict_masked_regions(image_tensor, num_predictions=3)
            results.append(result)
            
            # Create visualization
            fig = inference.visualize_prediction_quality(
                image_tensor,
                save_path=str(output_dir / f"{img_path.stem}_analysis.png")
            )
            plt.close(fig)
            
        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")
            continue
    
    # Multi-image representation analysis
    if len(images) > 1:
        print("Analyzing representations across images...")
        repr_analysis = inference.analyze_representations(
            images, labels,
            save_path=str(output_dir / "representation_analysis.png")
        )
        plt.close()
    
    # Save summary
    summary = {
        'model_path': str(model_path),
        'num_images': len(results),
        'avg_similarity': np.mean([r['summary']['avg_similarity'] for r in results]),
        'avg_loss': np.mean([r['summary']['avg_loss'] for r in results]),
        'image_results': [
            {
                'name': labels[i],
                'similarity': results[i]['summary']['avg_similarity'],
                'loss': results[i]['summary']['avg_loss']
            }
            for i in range(len(results))
        ]
    }
    
    with open(output_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✅ Inference complete!")
    print(f"Results saved to: {output_dir}")
    print(f"Average similarity: {summary['avg_similarity']:.3f}")
    print(f"Average loss: {summary['avg_loss']:.4f}")


def main():
    parser = argparse.ArgumentParser(description='I-JEPA Inference')
    
    # Required arguments
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--input', type=str, required=True,
                        help='Input image path or directory')
    
    # Optional arguments
    parser.add_argument('--output_dir', type=str, default='./inference_results',
                        help='Output directory for results')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (auto-detects if not specified)')
    parser.add_argument('--max_images', type=int, default=10,
                        help='Maximum number of images to process (for directories)')
    parser.add_argument('--strategy', type=str, default='multi_block',
                        choices=['random', 'block', 'multi_block'],
                        help='Masking strategy to use')
    parser.add_argument('--compare_strategies', action='store_true',
                        help='Compare all masking strategies')
    
    args = parser.parse_args()
    
    # Check if input is file or directory
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single image inference
        print(f"Running inference on single image: {input_path}")
        
        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize inference
        inference = IJEPAInference(args.model_path, args.device)
        
        # Load image
        image_tensor, image_pil = inference.load_image(str(input_path))
        
        if args.compare_strategies:
            # Compare all strategies
            results = inference.compare_strategies(image_tensor)
            
            # Create comparison visualization
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            strategies = ['random', 'block', 'multi_block']
            
            for i, strategy in enumerate(strategies):
                result = results[strategy]
                pred = result['predictions'][0]
                
                image_vis = inference._denormalize(image_tensor)
                axes[i].imshow(image_vis)
                inference._overlay_similarity_map(
                    axes[i], pred['target_mask'], pred['cosine_similarity']
                )
                axes[i].set_title(f"{strategy.title()}\nSim: {pred['mean_similarity']:.3f}")
                axes[i].axis('off')
            
            plt.suptitle('Masking Strategy Comparison')
            plt.tight_layout()
            plt.savefig(output_dir / f"{input_path.stem}_strategy_comparison.png", 
                       dpi=150, bbox_inches='tight')
            plt.close()
            
        else:
            # Single strategy analysis
            fig = inference.visualize_prediction_quality(
                image_tensor,
                save_path=str(output_dir / f"{input_path.stem}_analysis.png")
            )
            plt.close(fig)
        
        print(f"Results saved to: {output_dir}")
        
    elif input_path.is_dir():
        # Batch inference
        print(f"Running batch inference on directory: {input_path}")
        batch_inference(
            args.model_path,
            str(input_path),
            args.output_dir,
            args.device,
            args.max_images
        )
    else:
        print(f"Error: {input_path} is not a valid file or directory")


if __name__ == '__main__':
    main()