"""
Stage 1: Ontology-Aware Contrastive Learning Model.

This is the core model that learns embeddings using contrastive learning
on ontology-derived pairs with hard negative mining.
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch

from model.losses import get_loss_function
from utils import get_device

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model.base_encoder import BaseEncoder

logger = logging.getLogger(__name__)


class RareDisEmbedStage1(BaseEncoder):
    """Stage 1 model: SapBERT + Contrastive Learning.

    This model fine-tunes SapBERT using contrastive learning on
    ontology-derived pairs with hard negatives.

    Architecture:
        Input text -> SapBERT -> [CLS] -> Projection (768 -> 256) -> L2 norm -> embedding

    Args:
        base_model: HuggingFace model name (default: SapBERT)
        projection_dim: Dimension for projection head
        temperature: Temperature for contrastive loss
        loss_type: Type of contrastive loss ('infonce' or 'in_batch')
        freeze_encoder: Whether to freeze base encoder
        device: Device to use
    """

    def __init__(
            self,
            base_model: str = None,
            projection_dim: int = 256,
            projection_hidden_dim: Optional[int] = None,
            projection_dropout: float = 0.1,
            temperature: float = 0.05,
            loss_type: str = 'infonce',
            freeze_encoder: bool = False,
            bidirectional_loss: bool = False,
            pooling: str = 'cls',
            normalize_embeddings: bool = True,
            device: str = None
    ):
        """Initialize Stage 1 model."""
        if device is None:
            device = get_device()

        super().__init__(
            model_name=base_model,
            projection_dim=projection_dim,
            projection_hidden_dim=projection_hidden_dim,
            projection_dropout=projection_dropout,
            freeze_encoder=freeze_encoder,
            pooling=pooling,
            normalize_embeddings=normalize_embeddings,
            device=device
        )

        self.temperature = temperature
        self.loss_type = loss_type
        self.bidirectional_loss = bidirectional_loss

        # Initialize loss function
        self.loss_fn = get_loss_function(loss_type, temperature=temperature)

        logger.info("Stage 1 model initialized")
        self.print_model_info()

    def compute_contrastive_loss(
            self,
            anchor_emb: torch.Tensor,
            positive_emb: torch.Tensor,
            negative_embs: Optional[torch.Tensor] = None,
            negative_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute contrastive loss.

        Args:
            anchor_emb: Anchor embeddings (batch_size, emb_dim)
            positive_emb: Positive embeddings (batch_size, emb_dim)
            negative_embs: Negative embeddings (batch_size, num_negatives, emb_dim)
                          Required for 'infonce', optional for 'in_batch'

        Returns:
            Loss value
        """
        if self.loss_type == 'infonce':
            if negative_embs is None:
                raise ValueError("InfoNCE loss requires negative_embs")
            loss = self.loss_fn(anchor_emb, positive_emb, negative_embs, negative_mask=negative_mask)
            if self.bidirectional_loss:
                reverse = self.loss_fn(positive_emb, anchor_emb, negative_embs, negative_mask=negative_mask)
                loss = 0.5 * (loss + reverse)
            return loss
        if self.loss_type == 'in_batch':
            loss = self.loss_fn(anchor_emb, positive_emb)
            if self.bidirectional_loss:
                reverse = self.loss_fn(positive_emb, anchor_emb)
                loss = 0.5 * (loss + reverse)
            return loss
        raise ValueError(f"Unknown loss type: {self.loss_type}")

    def training_step(
            self,
            anchor_texts: List[str],
            positive_texts: List[str],
            negative_texts: Optional[List[List[str]]] = None,
            max_length: int = 512
    ) -> Dict[str, float]:
        """Perform a training step.

        Args:
            anchor_texts: List of anchor texts
            positive_texts: List of positive texts
            negative_texts: List of lists of negative texts (optional for in_batch)
            max_length: Maximum sequence length

        Returns:
            Dictionary with loss and metrics
        """
        self.train()

        # Tokenize anchors
        anchor_inputs = self.tokenizer(
            anchor_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        anchor_inputs = {k: v.to(self.device_name) for k, v in anchor_inputs.items()}

        # Tokenize positives
        positive_inputs = self.tokenizer(
            positive_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        positive_inputs = {k: v.to(self.device_name) for k, v in positive_inputs.items()}

        # Encode anchors and positives
        anchor_emb = self.forward(**anchor_inputs)
        positive_emb = self.forward(**positive_inputs)

        # Handle negatives
        negative_emb = None
        negative_mask = None
        if negative_texts is not None and any(len(negs) > 0 for negs in negative_texts):
            flat_negatives = [neg for negs in negative_texts for neg in negs]

            negative_inputs = self.tokenizer(
                flat_negatives,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors='pt'
            )
            negative_inputs = {k: v.to(self.device_name) for k, v in negative_inputs.items()}

            negative_emb_flat = self.forward(**negative_inputs)
            counts = [len(negs) for negs in negative_texts]
            negative_emb, negative_mask = self._reshape_negatives(negative_emb_flat, counts)

        # Compute loss
        loss = self.compute_contrastive_loss(
            anchor_emb,
            positive_emb,
            negative_emb,
            negative_mask=negative_mask
        )

        # Compute additional metrics
        with torch.no_grad():
            pos_sim = torch.sum(anchor_emb * positive_emb, dim=1).mean()

            if negative_emb is not None and negative_mask is not None:
                neg_sim = self._masked_negative_similarity(anchor_emb, negative_emb, negative_mask)
            else:
                neg_sim = torch.tensor(0.0, device=anchor_emb.device)

        return {
            'loss': loss.item(),
            'pos_similarity': pos_sim.item(),
            'neg_similarity': neg_sim.item(),
            'margin': (pos_sim - neg_sim).item()
        }

    @staticmethod
    def _reshape_negatives(
            negative_embeddings: torch.Tensor,
            counts: List[int]
    ) -> tuple:
        """Pad ragged negative embeddings and create mask."""
        if not counts:
            return None, None

        device = negative_embeddings.device
        batch_size = len(counts)
        max_neg = max(counts)
        emb_dim = negative_embeddings.size(-1)

        padded = negative_embeddings.new_zeros((batch_size, max_neg, emb_dim))
        mask = torch.zeros((batch_size, max_neg), dtype=torch.bool, device=device)

        offset = 0
        for idx, count in enumerate(counts):
            if count == 0:
                continue
            span = negative_embeddings[offset:offset + count]
            padded[idx, :count] = span
            mask[idx, :count] = True
            offset += count

        return padded, mask

    @staticmethod
    def _masked_negative_similarity(
            anchor_emb: torch.Tensor,
            negative_emb: torch.Tensor,
            negative_mask: torch.Tensor
    ) -> torch.Tensor:
        """Compute average similarity over valid negative pairs."""
        sims = torch.matmul(negative_emb, anchor_emb.unsqueeze(-1)).squeeze(-1)
        sims = sims.masked_select(negative_mask)
        if sims.numel() == 0:
            return torch.tensor(0.0, device=anchor_emb.device)
        return sims.mean()

    def get_embeddings_for_retrieval(
            self,
            texts: List[str],
            batch_size: int = 32,
            max_length: int = 512
    ) -> torch.Tensor:
        """Get embeddings for retrieval tasks.

        Args:
            texts: List of texts
            batch_size: Batch size for encoding
            max_length: Maximum sequence length

        Returns:
            Embeddings tensor (len(texts), output_dim)
        """
        return self.encode(texts, batch_size=batch_size, max_length=max_length)

    def retrieve(
            self,
            query_texts: List[str],
            candidate_texts: List[str],
            k: int = 10,
            batch_size: int = 32
    ) -> torch.Tensor:
        """Retrieve top-k candidates for each query.

        Args:
            query_texts: List of query texts
            candidate_texts: List of candidate texts
            k: Number of top candidates to retrieve
            batch_size: Batch size for encoding

        Returns:
            Indices of top-k candidates (len(query_texts), k)
        """
        from .base_encoder import retrieve_top_k

        # Encode queries and candidates
        query_emb = self.encode(query_texts, batch_size=batch_size)
        candidate_emb = self.encode(candidate_texts, batch_size=batch_size)

        # Move to GPU if available
        query_emb = query_emb.to(self.device_name)
        candidate_emb = candidate_emb.to(self.device_name)

        # Retrieve top-k
        top_k_indices = retrieve_top_k(query_emb, candidate_emb, k=k)

        return top_k_indices.cpu()

    def get_config(self) -> Dict:
        """Get model configuration."""
        config = super().get_config()
        config.update({
            'stage': 1,
            'temperature': self.temperature,
            'loss_type': self.loss_type,
            'bidirectional_loss': self.bidirectional_loss,
            'projection_hidden_dim': self.projection_hidden_dim,
            'projection_dropout': self.projection_dropout
        })
        return config

    @classmethod
    def load_from_checkpoint(
            cls,
            checkpoint_path: Union[str, Path],
            checkpoint_config: Dict = None
    ) -> 'RareDisEmbedStage1':
        """Load Stage 1 model from checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file
            checkpoint_config: Optional configuration dict (overrides checkpoint config)
            device: Optional device to load model on

        Returns:
            Loaded model instance
        """
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=get_device())
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        config = checkpoint_config or checkpoint.get('config') or {}

        if not config:
            config_path = checkpoint_path.parent / "config.json"
            if config_path.exists():
                try:
                    with open(config_path, 'r') as f:
                        config = json.load(f)
                except json.JSONDecodeError:
                    logger.warning(f"Failed to parse config.json at {config_path}; using defaults.")

        # Create model instance
        model = cls(
            base_model=config['base_model'],
            projection_dim=config.get('projection_dim', 512),
            projection_hidden_dim=config.get('projection_hidden_dim'),
            projection_dropout=config.get('projection_dropout', 0.1),
            temperature=config.get('temperature', 0.05),
            loss_type=config.get('loss_type', 'infonce'),
            bidirectional_loss=config.get('bidirectional_loss', False),
            freeze_encoder=config.get('freeze_encoder', False),
            pooling=config.get('pooling', 'cls'),
            normalize_embeddings=config.get('normalize_embeddings', True),
            device=get_device()
        )

        # Load weights
        model.load_state_dict(state_dict)
        logger.info(f"Stage 1 model loaded from {checkpoint_path}")

        return model


def create_stage1_model(config: Dict) -> RareDisEmbedStage1:
    """Factory function to create Stage 1 model from config.

    Args:
        config: Configuration dictionary

    Returns:
        Stage 1 model instance
    """
    return RareDisEmbedStage1(
        base_model=config['base_model'],
        projection_dim=config.get('projection_dim', 256),
        projection_hidden_dim=config.get('projection_hidden_dim'),
        projection_dropout=config.get('projection_dropout', 0.1),
        temperature=config.get('temperature', 0.05),
        loss_type=config.get('loss_type', 'infonce'),
        bidirectional_loss=config.get('bidirectional_loss', False),
        freeze_encoder=config.get('freeze_encoder', False),
        pooling=config.get('pooling', 'cls'),
        normalize_embeddings=config.get('normalize_embeddings', True),
        device=get_device()
    )


# Convenience function for inference
def load_stage1_model(checkpoint_path: str, checkpoint_config: Dict, device=None) -> RareDisEmbedStage1:
    model = RareDisEmbedStage1.load_from_checkpoint(checkpoint_path, checkpoint_config, device=device)
    model.eval()
    return model
