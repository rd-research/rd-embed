"""
Stage 2: Clinical Text Alignment using Perplexity's Architecture.

This module implements the Stage 2 model that aligns clinical text
(via clinical BERT variants like GatorTron, Clinical ModernBERT, or Bio_ClinicalBERT)
with Stage 1's rare disease embedding space.

Architecture (Perplexity Approach):
    Clinical Text → ClinicalRDEncoder → 512D (aligned to Stage 1 space)
    Entities → Stage 1 (frozen) → 512D

The clinical encoder learns to project into Stage 1's frozen embedding space
via contrastive learning.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from model.chunking import tokenize_with_overflow, aggregate_embeddings_by_counts
from model.losses import get_loss_function
from model.snomed_encoder import SnomedRDEncoder
from utils import get_device

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.base_encoder import BaseEncoder
from model.stage1_contrastive import RareDisEmbedStage1, load_stage1_model

logger = logging.getLogger(__name__)


class ClinicalRDEncoder(BaseEncoder):
    """Clinical text encoder that projects to Stage 1's rare disease space.

    This encoder takes clinical text (narrative notes) and projects them
    into the same 512D embedding space as Stage 1's medical entities.
    """

    def __init__(
        self,
        clinical_model: str,
        projection_dim: int = 512,
        projection_hidden_dim: Optional[int] = None,
        projection_dropout: float = 0.1,
        pooling: str = 'cls',
        freeze_encoder: bool = False,
        use_gradient_checkpointing: bool = False,
        device: str = None
    ):
        """Initialize clinical encoder for RD embedding space."""
        super().__init__(
            model_name=clinical_model,
            projection_dim=projection_dim,
            projection_hidden_dim=projection_hidden_dim,
            projection_dropout=projection_dropout,
            freeze_encoder=freeze_encoder,
            pooling=pooling,
            normalize_embeddings=True,
            use_gradient_checkpointing=use_gradient_checkpointing,
            device=device
        )

        logger.info(
            f"ClinicalRDEncoder initialized: model={clinical_model}, "
            f"projection_dim={projection_dim}, pooling={pooling}"
        )

    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        max_length: int = 512,
        show_progress: bool = False,
        use_chunking: bool = True,
        chunk_overlap_ratio: float = 0.25
    ) -> torch.Tensor:
        self.eval()
        all_embeddings = []

        iterator = range(0, len(texts), batch_size)
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="Encoding")

        with torch.no_grad():
            for i in iterator:
                batch_texts = texts[i:i + batch_size]

                if use_chunking:
                    # Tokenize with overflow to handle long texts
                    encoded, chunk_counts = tokenize_with_overflow(
                        self.tokenizer,
                        batch_texts,
                        max_length=max_length,
                        overlap_ratio=chunk_overlap_ratio
                    )

                    # Move to device
                    encoded = {k: v.to(self.device_name) for k, v in encoded.items()}

                    # Encode all chunks
                    chunk_embeddings = self.forward(**encoded)

                    # Aggregate chunks back to original texts
                    batch_embeddings = aggregate_embeddings_by_counts(
                        chunk_embeddings,
                        chunk_counts,
                        normalize=self.normalize_embeddings
                    )
                else:
                    # Standard tokenization (truncate if too long)
                    encoded = self.tokenizer(
                        batch_texts,
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                        return_tensors='pt'
                    )
                    encoded = {k: v.to(self.device_name) for k, v in encoded.items()}
                    batch_embeddings = self.forward(**encoded)

                all_embeddings.append(batch_embeddings.cpu())

        return torch.cat(all_embeddings, dim=0)

    def get_config(self) -> Dict:
        return {
            'clinical_model': self.model_name,
            'projection_dim': self.projection_dim,
            'projection_hidden_dim': self.projection_hidden_dim,
            'projection_dropout': self.projection_dropout,
            'pooling': self.pooling,
            'freeze_encoder': self.freeze_encoder,
            'use_gradient_checkpointing': self.use_gradient_checkpointing,
            'normalize_embeddings': self.normalize_embeddings,
            'model_type': 'clinical_rd_encoder'
        }

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        device: str = None
    ):
        """Load encoder from checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location=device)

        state_dict = checkpoint.get('model_state_dict', checkpoint)
        config = checkpoint.get('config', {})

        model = cls(
            clinical_model=config.get('clinical_model'),
            projection_dim=config.get('projection_dim', 512),
            projection_hidden_dim=config.get('projection_hidden_dim'),
            projection_dropout=config.get('projection_dropout', 0.1),
            pooling=config.get('pooling', 'cls'),
            freeze_encoder=config.get('freeze_encoder', False),
            use_gradient_checkpointing=config.get('use_gradient_checkpointing', False),
            device=device
        )

        model.load_state_dict(state_dict, strict=False)
        logger.info(f"ClinicalRDEncoder loaded from {checkpoint_path}")
        return model


class RareDisEmbedStage2(nn.Module):
    def __init__(
        self,
        clinical_encoder: ClinicalRDEncoder,
        entity_encoder: RareDisEmbedStage1,
        temperature: float = 0.05,
        loss_type: str = 'in_batch',
        bidirectional: bool = True,
        snomed_encoder: Optional['SnomedRDEncoder'] = None,
        snomed_embeddings: Optional[Dict[str, torch.Tensor]] = None,
        use_snomed_bridge: bool = False,
        snomed_bridge_text_snomed_weight: float = 0.3,
        snomed_bridge_snomed_hpo_weight: float = 0.2,
        snomed_bridge_overlap_weight: float = 0.1,
        freeze_entity_encoder: bool = True,
        preserve_entity_requires_grad: bool = False,
        device: str = None
    ):
        super().__init__()

        if device is None:
            device = get_device()

        self.clinical_encoder = clinical_encoder
        self.entity_encoder = entity_encoder
        self.temperature = temperature
        self.loss_type = loss_type
        self.bidirectional = bidirectional
        self.device_name = device

        # Optional SNOMED support
        self.snomed_encoder = snomed_encoder
        self.snomed_embeddings = snomed_embeddings
        self.use_snomed_bridge = use_snomed_bridge
        self.snomed_bridge_text_snomed_weight = snomed_bridge_text_snomed_weight
        self.snomed_bridge_snomed_hpo_weight = snomed_bridge_snomed_hpo_weight
        self.snomed_bridge_overlap_weight = snomed_bridge_overlap_weight
        self.freeze_entity_encoder = freeze_entity_encoder

        if self.freeze_entity_encoder:
            self.entity_encoder.eval()
            if not preserve_entity_requires_grad:
                for param in self.entity_encoder.parameters():
                    param.requires_grad = False
            logger.info("Entity encoder (Stage 1) frozen")
        else:
            self.entity_encoder.train()
            if not preserve_entity_requires_grad:
                for param in self.entity_encoder.parameters():
                    param.requires_grad = True
            logger.info("Entity encoder (Stage 1) unfrozen for training")

        # Initialize loss function
        self.loss_fn = get_loss_function(loss_type, temperature=temperature)

        # SNOMED bridge loss (optional)
        if use_snomed_bridge and snomed_encoder is not None:
            from model.snomed_encoder import SNOMEDBridgeLoss
            self.snomed_bridge_loss = SNOMEDBridgeLoss(
                text_snomed_weight=snomed_bridge_text_snomed_weight,
                snomed_hpo_weight=snomed_bridge_snomed_hpo_weight,
                overlap_weight=snomed_bridge_overlap_weight
            )
            logger.info("SNOMED bridge loss enabled")
        else:
            self.snomed_bridge_loss = None

        logger.info(
            f"Stage 2 model initialized: "
            f"clinical={clinical_encoder.model_name}, "
            f"projection_dim={clinical_encoder.projection_dim}, "
            f"loss={loss_type}, temp={temperature}, "
            f"snomed_encoder={snomed_encoder is not None}"
        )

    def encode_clinical_text(
        self,
        texts: List[str],
        batch_size: int = 32,
        max_length: int = 512,
        show_progress: bool = False,
        use_chunking: bool = True,
        chunk_overlap_ratio: float = 0.25
    ) -> torch.Tensor:
        """Encode clinical texts to embeddings.

        Args:
            texts: List of clinical texts
            batch_size: Batch size for encoding
            max_length: Maximum sequence length
            show_progress: Whether to show progress bar
            use_chunking: Whether to chunk long texts
            chunk_overlap_ratio: Chunk overlap ratio

        Returns:
            Clinical text embeddings (num_texts, 512)
        """
        return self.clinical_encoder.encode(
            texts=texts,
            batch_size=batch_size,
            max_length=max_length,
            show_progress=show_progress,
            use_chunking=use_chunking,
            chunk_overlap_ratio=chunk_overlap_ratio
        )

    def encode_entities(
        self,
        entity_texts: List[str],
        batch_size: int = 32,
        max_length: int = 512,
        show_progress: bool = False
    ) -> torch.Tensor:
        """Encode medical entities using frozen Stage 1 encoder.

        Args:
            entity_texts: List of entity text representations
            batch_size: Batch size for encoding
            max_length: Maximum sequence length
            show_progress: Whether to show progress bar

        Returns:
            Entity embeddings (num_entities, 512)
        """
        return self.entity_encoder.encode(
            texts=entity_texts,
            batch_size=batch_size,
            max_length=max_length,
            show_progress=show_progress
        )

    def encode_entity_text(
        self,
        entity_texts: List[str],
        batch_size: int = 32,
        max_length: int = 512,
        show_progress: bool = False
    ) -> torch.Tensor:
        """Alias for encode_entities (kept for evaluation compatibility)."""
        return self.encode_entities(
            entity_texts=entity_texts,
            batch_size=batch_size,
            max_length=max_length,
            show_progress=show_progress
        )

    def compute_cross_modal_loss(
        self,
        clinical_emb: torch.Tensor,
        entity_emb: torch.Tensor,
        entity_to_case: Optional[torch.Tensor] = None,
        entity_type_weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute contrastive loss between clinical text and entities.

        Args:
            clinical_emb: Clinical text embeddings (batch_size, emb_dim)
            entity_emb: Entity embeddings (num_entities, emb_dim)
            entity_to_case: Mapping from entity index to case index (num_entities,)
                           If None, assumes 1:1 correspondence
            entity_type_weights: Weights for different entity types (num_entities,)

        Returns:
            Contrastive loss value
        """
        # If entity_to_case is provided, align embeddings
        if entity_to_case is not None:
            # Each entity belongs to a case; gather clinical embeddings
            aligned_clinical_emb = clinical_emb[entity_to_case]

            # Compute loss between aligned pairs
            if entity_type_weights is not None:
                # Weighted loss (not implemented in base loss functions yet)
                # For now, compute unweighted and apply weights manually
                loss = self.loss_fn(aligned_clinical_emb, entity_emb)
                if self.bidirectional:
                    reverse_loss = self.loss_fn(entity_emb, aligned_clinical_emb)
                    loss = 0.5 * (loss + reverse_loss)
            else:
                loss = self.loss_fn(aligned_clinical_emb, entity_emb)
                if self.bidirectional:
                    reverse_loss = self.loss_fn(entity_emb, aligned_clinical_emb)
                    loss = 0.5 * (loss + reverse_loss)
        else:
            # 1:1 correspondence
            loss = self.loss_fn(clinical_emb, entity_emb)
            if self.bidirectional:
                reverse_loss = self.loss_fn(entity_emb, clinical_emb)
                loss = 0.5 * (loss + reverse_loss)

        return loss

    def forward(
        self,
        clinical_texts: List[str],
        entity_texts: List[str],
        max_length: int = 512,
        use_chunking: bool = True,
        chunk_overlap_ratio: float = 0.25
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass: encode clinical texts and entities.

        Args:
            clinical_texts: List of clinical texts
            entity_texts: List of entity texts
            max_length: Maximum sequence length
            use_chunking: Whether to chunk long texts
            chunk_overlap_ratio: Chunk overlap ratio

        Returns:
            Tuple of (clinical_embeddings, entity_embeddings)
        """
        clinical_emb = self.encode_clinical_text(
            texts=clinical_texts,
            batch_size=len(clinical_texts),
            max_length=max_length,
            use_chunking=use_chunking,
            chunk_overlap_ratio=chunk_overlap_ratio
        )

        with torch.no_grad():
            entity_emb = self.encode_entities(
                entity_texts=entity_texts,
                batch_size=len(entity_texts),
                max_length=max_length
            )

        return clinical_emb, entity_emb

    def get_config(self) -> Dict:
        """Get model configuration for checkpointing."""
        return {
            'clinical_encoder_config': self.clinical_encoder.get_config(),
            'entity_encoder_config': self.entity_encoder.get_config(),
            'temperature': self.temperature,
            'loss_type': self.loss_type,
            'bidirectional': self.bidirectional,
            'use_snomed_bridge': self.use_snomed_bridge,
            'snomed_bridge_text_snomed_weight': self.snomed_bridge_text_snomed_weight,
            'snomed_bridge_snomed_hpo_weight': self.snomed_bridge_snomed_hpo_weight,
            'snomed_bridge_overlap_weight': self.snomed_bridge_overlap_weight,
            'freeze_entity_encoder': self.freeze_entity_encoder,
            'snomed_encoder_config': self.snomed_encoder.get_config() if self.snomed_encoder else None,
            'model_type': 'stage2_clinical'
        }

    def save_checkpoint(self, save_path: Union[str, Path], epoch: Optional[int] = None):
        """Save model checkpoint.

        Args:
            save_path: Path to save checkpoint
            epoch: Optional epoch number
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'clinical_encoder_state_dict': self.clinical_encoder.state_dict(),
            'config': self.get_config(),
        }
        if self.snomed_encoder is not None:
            checkpoint['snomed_encoder_state_dict'] = self.snomed_encoder.state_dict()

        if epoch is not None:
            checkpoint['epoch'] = epoch

        torch.save(checkpoint, save_path)
        logger.info(f"Checkpoint saved to {save_path}")

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        stage1_checkpoint: Union[str, Path],
        stage1_config: Dict,
        device: str = None,
        clinical_model_override: Optional[str] = None
    ):
        """Load Stage 2 model from checkpoint.

        Args:
            checkpoint_path: Path to Stage 2 checkpoint
            stage1_checkpoint: Path to Stage 1 checkpoint (for entity encoder)
            device: Device to use
            clinical_model_override: Optional HuggingFace model name or local path

        Returns:
            Loaded Stage 2 model
        """
        checkpoint_path = Path(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location=device)

        config = checkpoint.get('config', {})
        clinical_config = config.get('clinical_encoder_config', {})

        clinical_model = clinical_model_override or clinical_config.get('clinical_model')
        if clinical_model_override and clinical_model_override != clinical_config.get('clinical_model'):
            logger.info(
                "Overriding clinical model from checkpoint "
                f"({clinical_config.get('clinical_model')}) with {clinical_model_override}"
            )

        # Load clinical encoder
        clinical_encoder = ClinicalRDEncoder(
            clinical_model=clinical_model,
            projection_dim=clinical_config.get('projection_dim', 512),
            projection_hidden_dim=clinical_config.get('projection_hidden_dim'),
            projection_dropout=clinical_config.get('projection_dropout', 0.1),
            pooling=clinical_config.get('pooling', 'cls'),
            freeze_encoder=clinical_config.get('freeze_encoder', False),
            use_gradient_checkpointing=clinical_config.get('use_gradient_checkpointing', False),
            device=device
        )

        # Load clinical encoder weights
        clinical_encoder.load_state_dict(
            checkpoint['clinical_encoder_state_dict'],
            strict=False
        )

        # Load entity encoder (Stage 1, frozen)
        entity_encoder = load_stage1_model(stage1_checkpoint, stage1_config, device=device)

        snomed_encoder = None
        if checkpoint.get('snomed_encoder_state_dict') is not None:
            from model.snomed_encoder import SnomedRDEncoder
            snomed_config = config.get('snomed_encoder_config') or {}
            snomed_encoder = SnomedRDEncoder(
                input_dim=snomed_config.get('input_dim', 512),
                output_dim=snomed_config.get('output_dim', 512),
                hidden_dim=snomed_config.get('hidden_dim'),
                dropout=snomed_config.get('dropout', 0.1),
                device=device
            )
            snomed_encoder.load_state_dict(checkpoint['snomed_encoder_state_dict'], strict=False)

        # Create Stage 2 model
        model = cls(
            clinical_encoder=clinical_encoder,
            entity_encoder=entity_encoder,
            temperature=config.get('temperature', 0.05),
            loss_type=config.get('loss_type', 'in_batch'),
            bidirectional=config.get('bidirectional', True),
            snomed_encoder=snomed_encoder,
            use_snomed_bridge=config.get('use_snomed_bridge', False),
            snomed_bridge_text_snomed_weight=config.get('snomed_bridge_text_snomed_weight', 0.3),
            snomed_bridge_snomed_hpo_weight=config.get('snomed_bridge_snomed_hpo_weight', 0.2),
            snomed_bridge_overlap_weight=config.get('snomed_bridge_overlap_weight', 0.1),
            freeze_entity_encoder=config.get('freeze_entity_encoder', True),
            device=device
        )

        logger.info(f"Stage 2 model loaded from {checkpoint_path}")
        return model


def create_stage2_model(
    model_config: Dict,
    stage1_checkpoint: Union[str, Path],
    device: str = None
) -> RareDisEmbedStage2:
    """Create Stage 2 model from config.

    Args:
        model_config: Model configuration dict with keys:
            - clinical_model: HuggingFace model name
            - projection_dim: Projection dimension (default 512)
            - clinical_pooling: Pooling strategy
            - temperature: Contrastive loss temperature
            - loss_type: Type of contrastive loss
            - bidirectional: Whether to use bidirectional loss
        stage1_checkpoint: Path to Stage 1 checkpoint
        device: Device to use

    Returns:
        Initialized Stage 2 model
    """
    if device is None:
        device = get_device(model_config.get('device'))

    # Get clinical model name
    clinical_model = model_config.get('clinical_model')
    if not clinical_model:
        # Fallback to clinical_model_choice
        clinical_model_choice = model_config.get('clinical_model_choice', 'clinical_modernbert')
        model_map = {
            'clinical_modernbert': 'Simonlee711/Clinical_ModernBERT',
            'gatortron': 'UFNLP/gatortron-base',
            'bio_clinicalbert': 'emilyalsentzer/Bio_ClinicalBERT',
        }
        clinical_model = model_map.get(clinical_model_choice, 'Simonlee711/Clinical_ModernBERT')
        logger.info(f"Using clinical model from choice '{clinical_model_choice}': {clinical_model}")

    # Create clinical encoder
    clinical_encoder = ClinicalRDEncoder(
        clinical_model=clinical_model,
        projection_dim=model_config.get('projection_dim', 512),
        projection_hidden_dim=model_config.get('clinical_projection_hidden_dim'),
        projection_dropout=model_config.get('clinical_projection_dropout', 0.1),
        pooling=model_config.get('clinical_pooling', 'cls'),
        freeze_encoder=model_config.get('freeze_clinical_encoder', False),
        use_gradient_checkpointing=model_config.get('clinical_use_gradient_checkpointing', False),
        device=device
    )

    # Load entity encoder (Stage 1, frozen)
    logger.info(f"Loading Stage 1 model from {stage1_checkpoint}")
    entity_encoder = load_stage1_model(stage1_checkpoint, device=device)

    # Create Stage 2 model
    model = RareDisEmbedStage2(
        clinical_encoder=clinical_encoder,
        entity_encoder=entity_encoder,
        temperature=model_config.get('temperature', 0.05),
        loss_type=model_config.get('loss_type', 'in_batch'),
        bidirectional=model_config.get('bidirectional', True),
        use_snomed_bridge=model_config.get('use_snomed_bridge', False),
        snomed_bridge_text_snomed_weight=model_config.get('snomed_bridge_text_snomed_weight', 0.3),
        snomed_bridge_snomed_hpo_weight=model_config.get('snomed_bridge_snomed_hpo_weight', 0.2),
        snomed_bridge_overlap_weight=model_config.get('snomed_bridge_overlap_weight', 0.1),
        freeze_entity_encoder=model_config.get('freeze_entity_encoder', True),
        device=device
    )

    logger.info("Stage 2 model created successfully")
    return model


def load_stage2_model(
    checkpoint_path: Union[str, Path],
    stage1_checkpoint: Union[str, Path],
    stage1_config: Dict,
    device: str = None,
    clinical_model_override: Optional[str] = None
) -> RareDisEmbedStage2:
    """Load Stage 2 model from checkpoint.

    Args:
        checkpoint_path: Path to Stage 2 checkpoint
        stage1_checkpoint: Path to Stage 1 checkpoint
        device: Device to use
        clinical_model_override: Optional HuggingFace model name or local path

    Returns:
        Loaded Stage 2 model
    """
    return RareDisEmbedStage2.load_from_checkpoint(
        checkpoint_path=checkpoint_path,
        stage1_checkpoint=stage1_checkpoint,
        stage1_config=stage1_config,
        device=device,
        clinical_model_override=clinical_model_override
    )
