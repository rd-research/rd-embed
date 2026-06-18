"""
SNOMED RD Encoder.

This module implements the SNOMED encoder that projects SNOMED codes
into Stage 1's rare disease embedding space using initialized embeddings
from HPO/Orphanet mappings.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

logger = logging.getLogger(__name__)


class SnomedRDEncoder(nn.Module):
    """SNOMED concepts encoder for rare disease embedding space.

    For each SNOMED code, we:
    1. Initialize embedding from mean of mapped HPO/Orphanet embeddings (via Stage 1)
    2. Apply a trainable projection head to refine the embedding
    3. Output 512D embedding aligned to Stage 1 space

    This encoder allows SNOMED codes to be used as queries alongside clinical text.
    """

    def __init__(
        self,
        input_dim: int = 512,
        output_dim: int = 512,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
        device: str = None
    ):
        """Initialize SNOMED encoder."""
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.device_name = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Projection head: can add hidden layer or keep simple
        if hidden_dim:
            self.proj = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
                nn.LayerNorm(output_dim)
            )
        else:
            self.proj = nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.LayerNorm(output_dim)
            )

        self.to(self.device_name)

        logger.info(
            f"SnomedRDEncoder initialized: "
            f"input_dim={input_dim}, output_dim={output_dim}, "
            f"hidden_dim={hidden_dim}"
        )

    def forward(self, z0_snomed: torch.Tensor) -> torch.Tensor:
        z = self.proj(z0_snomed)
        z = torch.nn.functional.normalize(z, p=2, dim=1)
        return z

    def encode_snomed_codes(
        self,
        snomed_codes: List[str],
        snomed_embeddings: Dict[str, torch.Tensor],
        aggregate: bool = True,
        use_grad: bool = False
    ) -> torch.Tensor:
        embeddings = []

        for code in snomed_codes:
            if code in snomed_embeddings:
                z0 = snomed_embeddings[code].to(self.device_name)
                embeddings.append(z0)
            else:
                logger.warning(f"SNOMED code {code} not found in embeddings")

        if not embeddings:
            # Return zero embedding if no codes found
            return torch.zeros(1, self.output_dim, device=self.device_name)

        embeddings = torch.stack(embeddings)  # (num_codes, 512)

        # Forward through projection
        if use_grad:
            projected = self.forward(embeddings)
        else:
            with torch.no_grad():
                projected = self.forward(embeddings)

        if aggregate and len(embeddings) > 1:
            # Mean pooling
            projected = projected.mean(dim=0, keepdim=True)

        return projected

    def encode_snomed_batch(
        self,
        snomed_code_lists: List[List[str]],
        snomed_embeddings: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        batch_embeddings = []

        for snomed_codes in snomed_code_lists:
            emb = self.encode_snomed_codes(
                snomed_codes,
                snomed_embeddings,
                aggregate=True
            )
            batch_embeddings.append(emb.squeeze(0))

        return torch.stack(batch_embeddings)

    def get_config(self) -> Dict:
        return {
            'input_dim': self.input_dim,
            'output_dim': self.output_dim,
            'hidden_dim': self.hidden_dim,
            'dropout': self.dropout,
            'model_type': 'snomed_rd_encoder'
        }

    def save_checkpoint(self, save_path: Union[str, Path]):
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.get_config()
        }, save_path)

        logger.info(f"SNOMED encoder checkpoint saved to {save_path}")

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        device: str = None
    ):
        checkpoint_path = Path(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location=device)

        config = checkpoint['config']
        model = cls(
            input_dim=config['input_dim'],
            output_dim=config['output_dim'],
            hidden_dim=config.get('hidden_dim'),
            dropout=config.get('dropout', 0.1),
            device=device
        )

        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"SNOMED encoder loaded from {checkpoint_path}")
        return model


class SNOMEDBridgeLoss(nn.Module):
    """Multi-level alignment loss using SNOMED as bridge.

    Three alignment levels:
    1. Text → SNOMED (informal narrative to clinical terminology)
    2. SNOMED → HPO (clinical terminology to formal phenotype)
    3. HPO overlap bonus (reward matching phenotypes)

    This loss is optional and can be added to Stage 2 training for
    enhanced alignment.
    """

    def __init__(
        self,
        text_snomed_weight: float = 0.3,
        snomed_hpo_weight: float = 0.2,
        overlap_weight: float = 0.1
    ):
        super().__init__()
        self.text_snomed_weight = text_snomed_weight
        self.snomed_hpo_weight = snomed_hpo_weight
        self.overlap_weight = overlap_weight

    def forward(
        self,
        clinical_text_emb: torch.Tensor,
        entity_emb: torch.Tensor,
        case_hpo_snomeds: List[List[str]],
        overlap_scores: torch.Tensor,
        snomed_encoder,
        snomed_embeddings: Dict[str, torch.Tensor],
        device: str
    ) -> Dict[str, torch.Tensor]:
        batch_size = clinical_text_emb.size(0)

        # Loss 1: Text → SNOMED alignment
        text_snomed_losses = []

        for i in range(batch_size):
            if not case_hpo_snomeds[i]:
                continue

            # Encode SNOMED concepts
            snomed_emb = snomed_encoder.encode_snomed_codes(
                case_hpo_snomeds[i],
                snomed_embeddings,
                aggregate=True,
                use_grad=True
            )

            # Similarity between text and SNOMED
            sim = torch.nn.functional.cosine_similarity(
                clinical_text_emb[i].unsqueeze(0),
                snomed_emb,
                dim=1
            )

            # Loss: encourage high similarity
            text_snomed_losses.append(1 - sim)

        L_text_snomed = (
            torch.stack(text_snomed_losses).mean()
            if text_snomed_losses
            else torch.tensor(0.0, device=device)
        )

        # Loss 3: HPO overlap bonus (negative because we want to maximize)
        L_overlap = -overlap_scores.mean()

        # Combined loss
        total_loss = (
            self.text_snomed_weight * L_text_snomed +
            self.overlap_weight * L_overlap
        )

        return {
            'total': total_loss,
            'text_snomed': L_text_snomed,
            'overlap': L_overlap
        }
