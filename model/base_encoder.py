"""
Base encoder module for RareDis-Embed.

Provides shared functionality for all encoder models including
checkpointing, device management, and encoding utilities.
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional, Dict, Union

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.chunking import tokenize_with_overflow, aggregate_embeddings_by_counts

logger = logging.getLogger(__name__)


class BaseEncoder(nn.Module):
    """Base encoder class with shared functionality.

    Provides common methods for:
    - Loading pretrained transformers
    - Batch encoding
    - Checkpoint saving/loading
    - Device management
    """

    def __init__(
            self,
            model_name: str,
            projection_dim: Optional[int] = None,
            projection_hidden_dim: Optional[int] = None,
            projection_dropout: float = 0.0,
            freeze_encoder: bool = False,
            pooling: str = 'cls',
            normalize_embeddings: bool = True,
            use_gradient_checkpointing: bool = False,
            device: str = None
    ):
        super().__init__()

        if device is None:
            from utils.utils import get_device
            device = get_device()

        self.model_name = model_name
        self.projection_dim = projection_dim
        self.projection_hidden_dim = projection_hidden_dim
        self.projection_dropout = projection_dropout
        self.freeze_encoder = freeze_encoder
        self.pooling = pooling
        self.normalize_embeddings = normalize_embeddings
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.device_name = device

        # Load tokenizer and model
        logger.info(f"Loading tokenizer and model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self._sync_tokenizer_max_length()

        # Get encoder hidden size
        self.hidden_size = self.encoder.config.hidden_size

        # Create projection head if specified
        if projection_dim is not None:
            if projection_hidden_dim:
                self.projection = nn.Sequential(
                    nn.Linear(self.hidden_size, projection_hidden_dim),
                    nn.GELU(),
                    nn.Dropout(projection_dropout),
                    nn.Linear(projection_hidden_dim, projection_dim),
                    nn.LayerNorm(projection_dim)
                )
            else:
                self.projection = nn.Sequential(
                    nn.Linear(self.hidden_size, projection_dim),
                    nn.LayerNorm(projection_dim)
                )
            self.output_dim = projection_dim
        else:
            self.projection = None
            self.output_dim = self.hidden_size

        # Freeze encoder if specified
        if freeze_encoder:
            self._freeze_encoder()
        elif use_gradient_checkpointing:
            if hasattr(self.encoder, "gradient_checkpointing_enable"):
                self.encoder.gradient_checkpointing_enable()
                if hasattr(self.encoder, "config"):
                    self.encoder.config.use_cache = False
                logger.info("Enabled gradient checkpointing for encoder")
            else:
                logger.warning("Gradient checkpointing not supported for this encoder")

        # Move to device
        self.to(self.device_name)

        # Validate pooling strategy after model is ready
        self._validate_pooling()

        logger.info(f"Encoder initialized: hidden_size={self.hidden_size}, output_dim={self.output_dim}")

    def _sync_tokenizer_max_length(self) -> None:
        """Align tokenizer max length with the encoder's positional limit."""
        model_max = getattr(self.encoder.config, "max_position_embeddings", None)
        if model_max is None:
            return
        tok_max = getattr(self.tokenizer, "model_max_length", None)
        if tok_max != model_max:
            logger.info(
                "Adjusting tokenizer max length from %s to %s to match encoder limits",
                tok_max,
                model_max
            )
            self.tokenizer.model_max_length = model_max
            if hasattr(self.tokenizer, "init_kwargs"):
                self.tokenizer.init_kwargs["model_max_length"] = model_max

    def _freeze_encoder(self):
        """Freeze encoder weights."""
        logger.info("Freezing encoder weights")
        for param in self.encoder.parameters():
            param.requires_grad = False

    def unfreeze_encoder(self):
        """Unfreeze encoder weights."""
        logger.info("Unfreezing encoder weights")
        for param in self.encoder.parameters():
            param.requires_grad = True

    def unfreeze_last_n_encoder_layers(self, n: int, include_pooler: bool = False) -> int:
        if n <= 0:
            return 0

        layers = None
        if hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layer"):
            layers = self.encoder.encoder.layer
        elif hasattr(self.encoder, "transformer") and hasattr(self.encoder.transformer, "layer"):
            layers = self.encoder.transformer.layer
        elif hasattr(self.encoder, "layers"):
            layers = self.encoder.layers
        elif hasattr(self.encoder, "h"):
            layers = self.encoder.h

        if layers is None:
            logger.warning("Unable to locate encoder layers for partial unfreezing")
            return 0

        total_layers = len(layers)
        n = min(n, total_layers)
        for layer in layers[-n:]:
            for param in layer.parameters():
                param.requires_grad = True

        if include_pooler and hasattr(self.encoder, "pooler") and self.encoder.pooler is not None:
            for param in self.encoder.pooler.parameters():
                param.requires_grad = True

        logger.info("Unfroze last %d/%d encoder layers", n, total_layers)
        return n

    def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            **kwargs
    ) -> torch.Tensor:
        """Forward pass through encoder.

        Args:
            input_ids: Token IDs (batch_size, seq_len)
            attention_mask: Attention mask (batch_size, seq_len)

        Returns:
            Encoded embeddings (batch_size, output_dim)
        """
        # Encode with transformer
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )

        # Pool transformer outputs
        embeddings = self._pool_outputs(outputs, attention_mask)

        # Apply projection if available
        if self.projection is not None:
            embeddings = self.projection(embeddings)

        if self.normalize_embeddings:
            embeddings = nn.functional.normalize(embeddings, p=2, dim=1)

        return embeddings

    def _pool_outputs(self, outputs, attention_mask=None):
        """Apply configured pooling strategy to transformer outputs."""
        if self.pooling == 'cls':
            return PoolingStrategy.cls_pooling(outputs, attention_mask)
        if self.pooling == 'mean':
            if attention_mask is None:
                raise ValueError("Attention mask required for mean pooling")
            return PoolingStrategy.mean_pooling(outputs, attention_mask)
        if self.pooling == 'max':
            if attention_mask is None:
                raise ValueError("Attention mask required for max pooling")
            return PoolingStrategy.max_pooling(outputs, attention_mask)
        if self.pooling == 'last':
            if attention_mask is None:
                raise ValueError("Attention mask required for last token pooling")
            return PoolingStrategy.last_token_pooling(outputs, attention_mask)
        raise ValueError(f"Unknown pooling strategy: {self.pooling}")

    def _validate_pooling(self):
        """Validate that pooling strategy is supported."""
        valid = {'cls', 'mean', 'max', 'last'}
        if self.pooling not in valid:
            raise ValueError(f"Invalid pooling strategy '{self.pooling}'. Choose from {valid}.")

    def encode(
            self,
            texts: List[str],
            batch_size: int = 32,
            max_length: int = 512,
            show_progress: bool = False,
            use_grad: bool = False,
            chunking: bool = True,
            chunk_overlap_ratio: float = 0.25
    ) -> torch.Tensor:
        was_training = self.training
        if not use_grad:
            self.eval()
        all_embeddings = []

        # Setup progress bar if requested
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(range(0, len(texts), batch_size), desc="Encoding")
        else:
            iterator = range(0, len(texts), batch_size)

        grad_context = torch.enable_grad if use_grad else torch.no_grad

        with grad_context():
            for i in iterator:
                batch_texts = texts[i:i + batch_size]

                if chunking:
                    inputs, counts = tokenize_with_overflow(
                        self.tokenizer,
                        batch_texts,
                        max_length=max_length,
                        overlap_ratio=chunk_overlap_ratio
                    )
                else:
                    inputs = self.tokenizer(
                        batch_texts,
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                        return_tensors='pt'
                    )
                    counts = None

                inputs = {k: v.to(self.device_name) for k, v in inputs.items()}
                embeddings = self.forward(**inputs)

                if counts:
                    embeddings = aggregate_embeddings_by_counts(embeddings, counts, normalize=self.normalize_embeddings)

                all_embeddings.append(embeddings.detach().cpu())

        if not use_grad and was_training:
            self.train()

        # Concatenate all embeddings
        all_embeddings = torch.cat(all_embeddings, dim=0)

        return all_embeddings

    def encode_single(self, text: str, max_length: int = 512, use_grad: bool = False) -> torch.Tensor:
        embeddings = self.encode(
            [text],
            batch_size=1,
            max_length=max_length,
            use_grad=use_grad
        )
        return embeddings[0]

    def get_config(self) -> Dict:
        return {
            'model_name': self.model_name,
            'projection_dim': self.projection_dim,
            'projection_hidden_dim': self.projection_hidden_dim,
            'projection_dropout': self.projection_dropout,
            'freeze_encoder': self.freeze_encoder,
            'pooling': self.pooling,
            'normalize_embeddings': self.normalize_embeddings,
            'hidden_size': self.hidden_size,
            'output_dim': self.output_dim
        }

    def save_checkpoint(
            self,
            save_dir: Union[str, Path],
            epoch: int,
            optimizer_state: Optional[Dict] = None,
            metrics: Optional[Dict] = None
    ):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save model weights
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.state_dict(),
            'config': self.get_config(),
            'metrics': metrics or {}
        }

        if optimizer_state is not None:
            checkpoint['optimizer_state_dict'] = optimizer_state

        checkpoint_path = save_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)

        # Save config as JSON
        config_path = save_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(self.get_config(), f, indent=2)

        logger.info(f"Checkpoint saved to {checkpoint_path}")

    @classmethod
    def load_checkpoint(
            cls,
            checkpoint_path: Union[str, Path],
            device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ) -> 'BaseEncoder':
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)

        # Get config
        config = checkpoint['config']

        # Create model instance
        model = cls(
            model_name=config['model_name'],
            projection_dim=config.get('projection_dim'),
            projection_hidden_dim=config.get('projection_hidden_dim'),
            projection_dropout=config.get('projection_dropout', 0.0),
            freeze_encoder=config.get('freeze_encoder', False),
            pooling=config.get('pooling', 'cls'),
            normalize_embeddings=config.get('normalize_embeddings', True),
            device=device
        )

        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])

        logger.info(f"Model loaded from {checkpoint_path}")
        logger.info(f"Epoch: {checkpoint.get('epoch', 'unknown')}")

        return model

    def count_parameters(self) -> Dict[str, int]:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            'total': total_params,
            'trainable': trainable_params,
            'frozen': total_params - trainable_params
        }

    def print_model_info(self):
        """Print model information."""
        logger.info("=" * 80)
        logger.info("MODEL INFORMATION")
        logger.info("=" * 80)
        logger.info(f"Model name: {self.model_name}")
        logger.info(f"Hidden size: {self.hidden_size}")
        logger.info(f"Output dim: {self.output_dim}")
        logger.info(f"Projection: {self.projection is not None}")
        logger.info(f"Frozen encoder: {self.freeze_encoder}")
        logger.info(f"Pooling: {self.pooling}")
        logger.info(f"L2 normalize: {self.normalize_embeddings}")
        logger.info(f"Device: {self.device_name}")

        param_counts = self.count_parameters()
        logger.info(f"Total parameters: {param_counts['total']:,}")
        logger.info(f"Trainable parameters: {param_counts['trainable']:,}")
        logger.info(f"Frozen parameters: {param_counts['frozen']:,}")
        logger.info("=" * 80)


class PoolingStrategy:
    """Pooling strategies for extracting embeddings from transformer outputs."""

    @staticmethod
    def cls_pooling(outputs, attention_mask=None):
        """Extract [CLS] token embedding."""
        return outputs.last_hidden_state[:, 0, :]

    @staticmethod
    def mean_pooling(outputs, attention_mask):
        """Mean pooling over all tokens (attention-masked)."""
        token_embeddings = outputs.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    @staticmethod
    def max_pooling(outputs, attention_mask):
        """Max pooling over all tokens (attention-masked)."""
        token_embeddings = outputs.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        token_embeddings[input_mask_expanded == 0] = -1e9  # Set padding tokens to large negative
        return torch.max(token_embeddings, dim=1)[0]

    @staticmethod
    def last_token_pooling(outputs, attention_mask):
        token_embeddings = outputs.last_hidden_state
        # Get the index of the last non-padding token for each sequence
        sequence_lengths = attention_mask.sum(dim=1) - 1  # -1 to get last token index
        batch_size = token_embeddings.shape[0]
        # Extract the last token embedding for each sequence in the batch
        return token_embeddings[torch.arange(batch_size, device=token_embeddings.device), sequence_lengths]


def cosine_similarity_matrix(embeddings1: torch.Tensor, embeddings2: torch.Tensor) -> torch.Tensor:
    # Normalize embeddings
    embeddings1 = nn.functional.normalize(embeddings1, p=2, dim=1)
    embeddings2 = nn.functional.normalize(embeddings2, p=2, dim=1)

    # Compute dot product
    similarity = torch.matmul(embeddings1, embeddings2.T)

    return similarity


def retrieve_top_k(
        query_embeddings: torch.Tensor,
        candidate_embeddings: torch.Tensor,
        k: int = 10
) -> torch.Tensor:
    # Compute similarity matrix
    similarity = cosine_similarity_matrix(query_embeddings, candidate_embeddings)

    # Get top-k indices
    top_k_indices = torch.topk(similarity, k=min(k, similarity.size(1)), dim=1)[1]

    return top_k_indices
