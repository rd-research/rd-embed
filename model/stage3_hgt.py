"""
Stage 3: Heterogeneous Graph Transformer (HGT) Enhancement.

This model uses Heterogeneous Graph Transformers to enhance embeddings
by leveraging multi-relational graph structure including:
- Disease-phenotype-gene relationships
- Gene Ontology annotations
- Pathway memberships
- Disease similarities
- Ontology hierarchies
"""

import logging
import os
import sys
import inspect
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HGTConv


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.stage1_contrastive import RareDisEmbedStage1
from utils import get_device
logger = logging.getLogger(__name__)


class RareDisEmbedStage3HGT(nn.Module):
    """Stage 3 model using Heterogeneous Graph Transformers.
    
    Architecture:
        Node features (from Stage 1) -> HGT layers -> Enhanced embeddings
        
    The HGT learns to propagate information across different node and edge types,
    with attention mechanisms that weight the importance of different relationships.
    """
    
    def __init__(
        self,
        stage1_model: RareDisEmbedStage1,
        node_types: List[str],
        edge_types: List[Tuple[str, str, str]],
        projection_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.3,
        residual_weight: float = 0.5,
        temperature: float = 0.05,
        device: str = None
    ):
        super().__init__()
        
        if device is None:
            device = get_device()
        
        self.device_name = device
        self.projection_dim = projection_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout
        self.temperature = temperature
        self.node_types = node_types
        self.edge_types = edge_types
        
        # Stage 1 encoder (frozen)
        self.text_encoder = stage1_model
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        self.text_encoder.eval()
        
        # HGT layers
        self.hgt_layers = nn.ModuleList()
        metadata = (node_types, edge_types)
        
        for _ in range(num_layers):
            self.hgt_layers.append(
                self._build_hgt_conv(
                    projection_dim=projection_dim,
                    metadata=metadata,
                    num_heads=num_heads,
                    dropout=dropout
                )
            )
        
        # Layer normalization per node type
        self.layer_norms = nn.ModuleDict({
            node_type: nn.LayerNorm(projection_dim)
            for node_type in node_types
        })
        
        # Learnable residual weight (can be trained)
        self.residual_alpha = nn.Parameter(torch.tensor(residual_weight))
        
        # Contrastive loss (no graph regularization!)
        from model.losses import InfoNCELoss
        self.contrastive_loss = InfoNCELoss(temperature=temperature)
        
        self.to(device)
        logger.info("Stage 3 HGT model initialized")
        self.print_model_info()

    @staticmethod
    def _build_hgt_conv(
        projection_dim: int,
        metadata: Tuple[List[str], List[Tuple[str, str, str]]],
        num_heads: int,
        dropout: float
    ) -> HGTConv:
        """Create HGTConv with optional dropout support across PyG versions."""
        kwargs = {
            "in_channels": projection_dim,
            "out_channels": projection_dim,
            "metadata": metadata,
            "heads": num_heads,
        }

        if "dropout" in inspect.signature(HGTConv.__init__).parameters:
            kwargs["dropout"] = dropout
        else:
            logger.warning(
                "HGTConv does not support dropout in this torch_geometric version; "
                "continuing without it."
            )

        return HGTConv(**kwargs)
    
    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through HGT layers.
        
        Args:
            x_dict: Dict mapping node types to feature tensors
            edge_index_dict: Dict mapping edge types to edge indices
            
        Returns:
            Dict mapping node types to enhanced embeddings
        """
        # Store input for residual connection
        x_dict_input = {k: v.clone() for k, v in x_dict.items()}
        
        # Pass through HGT layers
        for i, hgt_layer in enumerate(self.hgt_layers):
            x_dict = hgt_layer(x_dict, edge_index_dict)
            
            # Apply ELU activation (except last layer)
            if i < len(self.hgt_layers) - 1:
                x_dict = {k: F.elu(v) for k, v in x_dict.items()}
        
        # Apply layer norm, residual, and final normalization per node type
        x_dict_output = {}
        alpha = torch.sigmoid(self.residual_alpha)  # Constrain to [0, 1]
        
        for node_type in self.node_types:
            if node_type not in x_dict:
                continue
                
            # Layer norm
            x = self.layer_norms[node_type](x_dict[node_type])
            
            # Normalize before residual (CRITICAL FIX!)
            x = F.normalize(x, p=2, dim=1)
            x_input = F.normalize(x_dict_input[node_type], p=2, dim=1)
            
            # Weighted residual connection
            x = alpha * x + (1 - alpha) * x_input
            
            # Final normalization
            x = F.normalize(x, p=2, dim=1)
            
            x_dict_output[node_type] = x
        
        return x_dict_output
    
    def encode_texts_to_node_features(
        self,
        texts: List[str],
        batch_size: int = 32
    ) -> torch.Tensor:
        with torch.no_grad():
            features = self.text_encoder.encode(texts, batch_size=batch_size)
        return features
    
    def get_enhanced_embeddings(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
        node_type: str
    ) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            enhanced = self.forward(x_dict, edge_index_dict)
        return enhanced[node_type]
    
    def compute_contrastive_loss(
        self,
        anchor_emb: torch.Tensor,
        positive_emb: torch.Tensor,
        negative_embs: torch.Tensor,
        negative_mask: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        if sample_weights is None:
            return self.contrastive_loss(
                anchor_emb,
                positive_emb,
                negative_embs,
                negative_mask
            )

        # Weighted per-sample loss (keeps sampling distribution intact)
        pos_sim = torch.sum(anchor_emb * positive_emb, dim=1, keepdim=True)
        neg_sim = torch.matmul(negative_embs, anchor_emb.unsqueeze(-1)).squeeze(-1)

        if negative_mask is not None:
            fill_value = torch.finfo(neg_sim.dtype).min
            neg_sim = neg_sim.masked_fill(~negative_mask.bool(), fill_value)

        logits = torch.cat([pos_sim, neg_sim], dim=1) / self.temperature
        labels = torch.zeros(anchor_emb.size(0), dtype=torch.long, device=anchor_emb.device)
        loss_per_sample = F.cross_entropy(logits, labels, reduction='none')

        weights = sample_weights.to(loss_per_sample.device).float()
        if weights.dim() > 1:
            if weights.shape[0] == loss_per_sample.shape[0] and weights.shape[1] == 1:
                weights = weights.squeeze(1)
            elif weights.numel() == loss_per_sample.numel():
                weights = weights.view(-1)
            elif weights.shape[0] == loss_per_sample.shape[0]:
                weights = weights.mean(dim=1)
            else:
                logger.warning(
                    "Sample weights shape %s does not match loss shape %s; skipping weights.",
                    tuple(weights.shape),
                    tuple(loss_per_sample.shape)
                )
                return loss_per_sample.mean()
        weights = weights / weights.mean().clamp(min=1e-6)
        return (loss_per_sample * weights).mean()
    
    def training_step(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
        anchor_indices: Dict[str, torch.Tensor],
        positive_indices: Dict[str, torch.Tensor],
        negative_indices: Dict[str, torch.Tensor],
        positive_weights: Optional[Dict[str, torch.Tensor]] = None,
        negative_mask: Optional[Dict[str, torch.Tensor]] = None,
        positive_types: Optional[Dict[str, List[str]]] = None
    ) -> Tuple[torch.Tensor, Dict]:

        # Forward pass
        enhanced_dict = self.forward(x_dict, edge_index_dict)
        
        # Compute loss for each node type
        total_loss = 0.0
        loss_components = {}
        
        for node_type in anchor_indices.keys():
            if node_type not in enhanced_dict:
                continue
            
            embeddings = enhanced_dict[node_type]
            
            # Get anchor, positive, negative embeddings
            anchor_emb = embeddings[anchor_indices[node_type]]
            pos_idx = positive_indices[node_type]
            pos_types = None
            if positive_types:
                pos_types = positive_types.get(node_type)

            # Gather negative embeddings
            neg_idx = negative_indices[node_type]  # (batch_size, num_negatives)
            if neg_idx.dim() == 1:
                neg_idx = neg_idx.unsqueeze(1)
            if neg_idx.numel() == 0:
                continue
            if neg_idx.dtype != torch.long:
                neg_idx = neg_idx.long()
            batch_size, num_neg = neg_idx.shape

            mask = negative_mask[node_type] if negative_mask else None
            if mask is not None:
                if mask.dim() == 1:
                    mask = mask.view(batch_size, -1)
                if mask.shape != neg_idx.shape:
                    mask = None

            if not pos_types:
                # Default: positives are same type as anchors
                positive_emb = embeddings[pos_idx]
                neg_emb = embeddings[neg_idx.view(-1)].view(batch_size, num_neg, -1)
                sample_weights = None
                if positive_weights:
                    sample_weights = positive_weights.get(node_type)
                loss = self.compute_contrastive_loss(
                    anchor_emb,
                    positive_emb,
                    neg_emb,
                    mask,
                    sample_weights
                )
                total_loss += loss
                loss_components[f'contrastive_{node_type}'] = loss.item()
                continue

            # Cross-type positives: group by positive type
            type_to_indices = defaultdict(list)
            for i, p_type in enumerate(pos_types):
                type_to_indices[p_type].append(i)

            for p_type, indices in type_to_indices.items():
                if p_type not in enhanced_dict:
                    continue
                idx_tensor = torch.tensor(indices, device=anchor_emb.device)
                anchor_sub = anchor_emb.index_select(0, idx_tensor)
                pos_sub_idx = pos_idx.index_select(0, idx_tensor)
                pos_emb = enhanced_dict[p_type][pos_sub_idx]

                neg_sub_idx = neg_idx.index_select(0, idx_tensor)
                neg_emb = enhanced_dict[p_type][neg_sub_idx.view(-1)].view(len(indices), num_neg, -1)

                mask_sub = None
                if mask is not None:
                    mask_sub = mask.index_select(0, idx_tensor)

                weights_sub = None
                if positive_weights:
                    weights = positive_weights.get(node_type)
                    if weights is not None:
                        weights_sub = weights.index_select(0, idx_tensor)

                loss = self.compute_contrastive_loss(
                    anchor_sub,
                    pos_emb,
                    neg_emb,
                    mask_sub,
                    weights_sub
                )
                total_loss += loss
                loss_components[f'contrastive_{node_type}_to_{p_type}'] = loss.item()
        
        loss_components['total'] = total_loss.item()
        
        return total_loss, loss_components
    
    def get_config(self) -> Dict:
        """Get model configuration."""
        return {
            'stage': 3,
            'architecture': 'HGT',
            'projection_dim': self.projection_dim,
            'num_heads': self.num_heads,
            'num_layers': self.num_layers,
            'dropout': self.dropout,
            'residual_alpha': self.residual_alpha.item(),
            'temperature': self.temperature,
            'node_types': self.node_types,
            'num_edge_types': len(self.edge_types),
            'text_encoder_config': self.text_encoder.get_config()
        }
    
    def print_model_info(self):
        """Print model information."""
        logger.info("=" * 80)
        logger.info("STAGE 3 HGT MODEL INFORMATION")
        logger.info("=" * 80)
        logger.info(f"Architecture: Heterogeneous Graph Transformer")
        logger.info(f"Projection dim: {self.projection_dim}")
        logger.info(f"HGT layers: {self.num_layers}")
        logger.info(f"Attention heads: {self.num_heads}")
        logger.info(f"Dropout: {self.dropout}")
        logger.info(f"Residual weight: {torch.sigmoid(self.residual_alpha).item():.3f}")
        logger.info(f"Node types: {len(self.node_types)}")
        logger.info(f"  {', '.join(self.node_types)}")
        logger.info(f"Edge types: {len(self.edge_types)}")
        for src, rel, dst in self.edge_types[:10]:  # Show first 10
            logger.info(f"  ({src}, {rel}, {dst})")
        if len(self.edge_types) > 10:
            logger.info(f"  ... and {len(self.edge_types) - 10} more")
        
        # Count parameters
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"  Trainable (HGT): {trainable_params:,}")
        logger.info(f"  Frozen (Stage 1): {frozen_params:,}")
        logger.info(f"Device: {self.device_name}")
        logger.info("=" * 80)
    
    def save_checkpoint(
        self,
        save_dir: Union[str, Path],
        epoch: int,
        optimizer_state: Optional[Dict] = None,
        metrics: Optional[Dict] = None
    ):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save only trainable parameters
        hgt_state = {
            'hgt_layers': self.hgt_layers.state_dict(),
            'layer_norms': self.layer_norms.state_dict(),
            'residual_alpha': self.residual_alpha.data
        }
        
        checkpoint = {
            'epoch': epoch,
            'hgt_state_dict': hgt_state,
            'config': self.get_config(),
            'metrics': metrics or {}
        }
        
        if optimizer_state is not None:
            checkpoint['optimizer_state_dict'] = optimizer_state
        
        checkpoint_path = save_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        logger.info(f"Stage 3 HGT checkpoint saved to {checkpoint_path}")
    
    @classmethod
    def load_from_checkpoint(
        cls,
        stage1_checkpoint: Union[str, Path],
        stage3_checkpoint: Union[str, Path],
        node_types: List[str],
        edge_types: List[Tuple[str, str, str]],
        stage1_config: Dict = None,
        stage3_config: Dict = None
    ) -> 'RareDisEmbedStage3HGT':
        stage1_checkpoint = Path(stage1_checkpoint)
        stage3_checkpoint = Path(stage3_checkpoint)
        
        if not stage1_checkpoint.exists():
            raise FileNotFoundError(f"Stage 1 checkpoint not found: {stage1_checkpoint}")
        if not stage3_checkpoint.exists():
            raise FileNotFoundError(f"Stage 3 checkpoint not found: {stage3_checkpoint}")
        
        # Load Stage 1
        logger.info(f"Loading Stage 1 from {stage1_checkpoint}")
        stage1_model = RareDisEmbedStage1.load_from_checkpoint(
            stage1_checkpoint,
            checkpoint_config=stage1_config
        )
        
        # Load Stage 3 checkpoint
        logger.info(f"Loading Stage 3 HGT from {stage3_checkpoint}")
        device = get_device()
        checkpoint = torch.load(stage3_checkpoint, map_location=device)
        
        # Get config from checkpoint or use provided
        config = stage3_config or checkpoint.get('config', {})
        
        # Create model
        model = cls(
            stage1_model=stage1_model,
            node_types=node_types,
            edge_types=edge_types,
            projection_dim=config.get('projection_dim', 256),
            num_heads=config.get('num_heads', 4),
            num_layers=config.get('num_layers', 1),
            dropout=config.get('dropout', 0.3),
            residual_weight=config.get('residual_alpha', 0.5),
            temperature=config.get('temperature', 0.05),
            device=device
        )
        
        if 'hgt_state_dict' in checkpoint:
            hgt_state = checkpoint['hgt_state_dict']
            model.hgt_layers.load_state_dict(hgt_state['hgt_layers'])
            model.layer_norms.load_state_dict(hgt_state['layer_norms'])
            model.residual_alpha.data = hgt_state['residual_alpha']
        else:
            state_dict = checkpoint.get('model_state_dict', checkpoint)
            model.load_state_dict(state_dict, strict=False)
        
        model.eval()
        logger.info("Stage 3 HGT model loaded successfully")
        
        return model


def create_stage3_hgt_model(
    model_config: Dict,
    stage1_checkpoint: Union[str, Path],
    stage1_config: Dict,
    node_types: List[str],
    edge_types: List[Tuple[str, str, str]]
) -> RareDisEmbedStage3HGT:
    # Load Stage 1
    logger.info(f"Loading Stage 1 model from {stage1_checkpoint}")
    stage1_model = RareDisEmbedStage1.load_from_checkpoint(stage1_checkpoint, stage1_config)
    
    # Create Stage 3 HGT
    model = RareDisEmbedStage3HGT(
        stage1_model=stage1_model,
        node_types=node_types,
        edge_types=edge_types,
        projection_dim=model_config.get('projection_dim', 256),
        num_heads=model_config.get('num_heads', 4),
        num_layers=model_config.get('num_layers', 1),
        dropout=model_config.get('dropout', 0.3),
        residual_weight=model_config.get('residual_weight', 0.5),
        temperature=model_config.get('temperature', 0.05),
        device=model_config.get('device')
    )
    
    return model
