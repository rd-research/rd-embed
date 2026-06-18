"""
Loss functions for RD-Embed.

This module implements various contrastive and regularization losses:
- InfoNCE (NT-Xent) for contrastive learning
- Cross-modal contrastive loss
- Graph Laplacian regularization
- Combined losses
"""

import logging
import os
import sys
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

logger = logging.getLogger(__name__)


class InfoNCELoss(nn.Module):
    """Normalized Temperature-scaled Cross Entropy (NT-Xent) loss with masking."""

    def __init__(self, temperature: float = 0.05, reduction: str = 'mean'):
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction

    def forward(
            self,
            anchor_emb: torch.Tensor,
            positive_emb: torch.Tensor,
            negative_embs: torch.Tensor,
            negative_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute InfoNCE loss with optional ragged negatives.

        Args:
            anchor_emb: Anchor embeddings (batch_size, emb_dim)
            positive_emb: Positive embeddings (batch_size, emb_dim)
            negative_embs: Negative embeddings (batch_size, max_negatives, emb_dim)
            negative_mask: Mask for valid negatives (batch_size, max_negatives)

        Returns:
            Loss value
        """
        if negative_embs is None:
            raise ValueError("InfoNCE loss requires explicit negative embeddings")

        batch_size = anchor_emb.size(0)

        # Compute similarities
        pos_sim = torch.sum(anchor_emb * positive_emb, dim=1, keepdim=True)  # (batch_size, 1)

        # (batch_size, max_negatives)
        neg_sim = torch.matmul(negative_embs, anchor_emb.unsqueeze(-1)).squeeze(-1)

        if negative_mask is not None:
            # Use dtype-appropriate minimum to avoid overflow in half precision
            fill_value = torch.finfo(neg_sim.dtype).min
            neg_sim = neg_sim.masked_fill(~negative_mask.bool(), fill_value)

        logits = torch.cat([pos_sim, neg_sim], dim=1) / self.temperature

        labels = torch.zeros(batch_size, dtype=torch.long, device=anchor_emb.device)

        loss = F.cross_entropy(logits, labels, reduction=self.reduction)

        return loss


class InBatchNegativesLoss(nn.Module):
    """Contrastive loss with in-batch negatives.

    Uses all other samples in the batch as negative examples,
    which is more memory-efficient than explicit hard negatives.

    Args:
        temperature: Temperature parameter
    """

    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temperature = temperature

    def forward(
            self,
            anchor_emb: torch.Tensor,
            positive_emb: torch.Tensor
    ) -> torch.Tensor:
        """Compute contrastive loss with in-batch negatives.

        Args:
            anchor_emb: Anchor embeddings (batch_size, emb_dim)
            positive_emb: Positive embeddings (batch_size, emb_dim)

        Returns:
            Loss value
        """
        batch_size = anchor_emb.size(0)

        # Compute all pairwise similarities
        # (batch_size, emb_dim) x (emb_dim, batch_size) -> (batch_size, batch_size)
        similarity_matrix = torch.matmul(anchor_emb, positive_emb.T) / self.temperature

        # Labels: diagonal elements are positive pairs
        labels = torch.arange(batch_size, device=anchor_emb.device)

        # Compute cross-entropy loss
        loss = F.cross_entropy(similarity_matrix, labels)

        return loss


class TripletLoss(nn.Module):
    """Triplet loss with margin.

    Encourages anchor to be closer to positive than to negative by at least margin.

    Args:
        margin: Margin value
        reduction: Loss reduction method
    """

    def __init__(self, margin: float = 1.0, reduction: str = 'mean'):
        super().__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(
            self,
            anchor_emb: torch.Tensor,
            positive_emb: torch.Tensor,
            negative_emb: torch.Tensor
    ) -> torch.Tensor:
        """Compute triplet loss.

        Args:
            anchor_emb: Anchor embeddings (batch_size, emb_dim)
            positive_emb: Positive embeddings (batch_size, emb_dim)
            negative_emb: Negative embeddings (batch_size, emb_dim)

        Returns:
            Loss value
        """
        # Compute distances
        pos_dist = F.pairwise_distance(anchor_emb, positive_emb, p=2)
        neg_dist = F.pairwise_distance(anchor_emb, negative_emb, p=2)

        # Triplet loss: max(0, pos_dist - neg_dist + margin)
        loss = F.relu(pos_dist - neg_dist + self.margin)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class CrossModalContrastiveLoss(nn.Module):
    """Cross-modal contrastive loss for aligning two different encoders.

    Used in Stage 2 to align clinical text (ClinicalBERT) with
    entity embeddings (SapBERT).

    Args:
        temperature: Temperature parameter
    """

    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temperature = temperature

    def forward(
            self,
            modal1_emb: torch.Tensor,
            modal2_emb: torch.Tensor
    ) -> torch.Tensor:
        """Compute bidirectional cross-modal contrastive loss.

        Args:
            modal1_emb: Embeddings from first modality (batch_size, emb_dim)
            modal2_emb: Embeddings from second modality (batch_size, emb_dim)

        Returns:
            Loss value
        """
        batch_size = modal1_emb.size(0)

        # Compute similarity matrix
        similarity = torch.matmul(modal1_emb, modal2_emb.T) / self.temperature

        # Labels: diagonal elements are matching pairs
        labels = torch.arange(batch_size, device=modal1_emb.device)

        # Bidirectional loss
        loss_modal1_to_modal2 = F.cross_entropy(similarity, labels)
        loss_modal2_to_modal1 = F.cross_entropy(similarity.T, labels)

        # Average bidirectional losses
        loss = (loss_modal1_to_modal2 + loss_modal2_to_modal1) / 2

        return loss


class MultiPositiveContrastiveLoss(nn.Module):
    """Multi-positive cross-modal contrastive loss with optional debiasing.

    This loss supports multiple positives per query (e.g., a clinical note
    aligning to disease + gene entities) and optional down-weighting of negatives.
    """

    def __init__(
            self,
            temperature: float = 0.05,
            debiased: bool = False,
            negative_weight: float = 1.0,
            bidirectional: bool = True
    ):
        super().__init__()
        self.temperature = temperature
        self.debiased = debiased
        self.negative_weight = negative_weight
        self.bidirectional = bidirectional

    def _apply_negative_weight(self, logits: torch.Tensor, pos_mask: torch.Tensor) -> torch.Tensor:
        if not self.debiased or self.negative_weight == 1.0:
            return logits
        return torch.where(pos_mask, logits, logits * self.negative_weight)

    def forward(
            self,
            clinical_emb: torch.Tensor,
            entity_emb: torch.Tensor,
            entity_to_case: torch.Tensor,
            entity_type_weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute multi-positive contrastive loss.

        Args:
            clinical_emb: Clinical embeddings (batch_size, emb_dim)
            entity_emb: Entity embeddings (num_entities, emb_dim)
            entity_to_case: Tensor mapping each entity to its clinical index (num_entities,)
            entity_type_weights: Optional weights per entity (num_entities,)

        Returns:
            Loss value
        """
        if entity_to_case is None:
            raise ValueError("entity_to_case must be provided for multi-positive loss.")

        device = clinical_emb.device
        batch_size = clinical_emb.size(0)
        num_entities = entity_emb.size(0)

        if num_entities == 0:
            return torch.zeros((), device=device)

        # Clinical -> entity direction
        logits = torch.matmul(clinical_emb, entity_emb.T) / self.temperature
        case_idx = torch.arange(batch_size, device=device)
        pos_mask = entity_to_case.unsqueeze(0) == case_idx.unsqueeze(1)
        logits = self._apply_negative_weight(logits, pos_mask)
        log_probs = torch.log_softmax(logits, dim=1)

        losses = []
        for i in range(batch_size):
            pos_idx = torch.nonzero(pos_mask[i], as_tuple=False).squeeze(1)
            if pos_idx.numel() == 0:
                continue
            if entity_type_weights is not None:
                weights = entity_type_weights[pos_idx]
                weights = weights / weights.sum()
                loss_i = -(log_probs[i, pos_idx] * weights).sum()
            else:
                loss_i = -log_probs[i, pos_idx].mean()
            losses.append(loss_i)

        loss_forward = torch.stack(losses).mean() if losses else torch.zeros((), device=device)

        if not self.bidirectional:
            return loss_forward

        # Entity -> clinical direction
        logits_t = torch.matmul(entity_emb, clinical_emb.T) / self.temperature
        pos_mask_t = case_idx.unsqueeze(0) == entity_to_case.unsqueeze(1)
        logits_t = self._apply_negative_weight(logits_t, pos_mask_t)
        log_probs_t = torch.log_softmax(logits_t, dim=1)

        losses_t = []
        for j in range(num_entities):
            case_j = entity_to_case[j].item()
            loss_j = -log_probs_t[j, case_j]
            if entity_type_weights is not None:
                loss_j = loss_j * entity_type_weights[j]
            losses_t.append(loss_j)

        loss_backward = torch.stack(losses_t).mean() if losses_t else torch.zeros((), device=device)

        return (loss_forward + loss_backward) / 2


class GraphLaplacianRegularization(nn.Module):
    """Graph Laplacian regularization loss.

    Encourages connected nodes in the graph to have similar embeddings.
    Used in Stage 3 GNN training.

    Args:
        weight: Weight for the regularization term
    """

    def __init__(self, weight: float = 0.1):
        super().__init__()
        self.weight = weight

    def forward(
            self,
            node_embeddings: torch.Tensor,
            edge_index: torch.Tensor,
            edge_weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute graph Laplacian regularization.

        Args:
            node_embeddings: Node embeddings (num_nodes, emb_dim)
            edge_index: Edge indices (2, num_edges) in COO format
            edge_weights: Optional edge weights (num_edges,)

        Returns:
            Regularization loss value
        """
        if edge_weights is None:
            edge_weights = torch.ones(edge_index.size(1), device=node_embeddings.device)

        # Get source and target node embeddings
        source_nodes = edge_index[0]
        target_nodes = edge_index[1]

        source_emb = node_embeddings[source_nodes]
        target_emb = node_embeddings[target_nodes]

        # Compute squared distance for each edge
        squared_dist = torch.sum((source_emb - target_emb) ** 2, dim=1)

        # Weight by edge weights
        weighted_dist = squared_dist * edge_weights

        # Sum and normalize
        loss = weighted_dist.sum() / edge_index.size(1)

        return self.weight * loss


class CombinedLoss(nn.Module):
    """Combined loss for multi-objective training.

    Combines contrastive loss with graph regularization for Stage 3.

    Args:
        contrastive_weight: Weight for contrastive loss
        graph_reg_weight: Weight for graph regularization
        temperature: Temperature for contrastive loss
    """

    def __init__(
            self,
            contrastive_weight: float = 1.0,
            graph_reg_weight: float = 0.1,
            temperature: float = 0.05
    ):
        super().__init__()
        self.contrastive_weight = contrastive_weight
        self.graph_reg_weight = graph_reg_weight

        self.contrastive_loss = InfoNCELoss(temperature=temperature)
        self.graph_reg_loss = GraphLaplacianRegularization(weight=graph_reg_weight)

    def forward(
            self,
            anchor_emb: torch.Tensor,
            positive_emb: torch.Tensor,
            negative_embs: torch.Tensor,
            negative_mask: Optional[torch.Tensor] = None,
            node_embeddings: Optional[torch.Tensor] = None,
            edge_index: Optional[torch.Tensor] = None,
            edge_weights: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, dict]:
        """Compute combined loss.

        Args:
            anchor_emb: Anchor embeddings
            positive_emb: Positive embeddings
            negative_embs: Negative embeddings
            node_embeddings: Node embeddings for graph reg (optional)
            edge_index: Edge indices for graph reg (optional)
            edge_weights: Edge weights for graph reg (optional)

        Returns:
            Tuple of (total_loss, loss_dict)
        """
        # Contrastive loss
        contrastive = self.contrastive_loss(
            anchor_emb,
            positive_emb,
            negative_embs,
            negative_mask=negative_mask
        )
        total_loss = self.contrastive_weight * contrastive

        loss_dict = {
            'contrastive': contrastive.item(),
            'total': total_loss.item()
        }

        # Graph regularization (if provided)
        if node_embeddings is not None and edge_index is not None:
            graph_reg = self.graph_reg_loss(node_embeddings, edge_index, edge_weights)
            total_loss = total_loss + graph_reg
            loss_dict['graph_reg'] = graph_reg.item()
            loss_dict['total'] = total_loss.item()

        return total_loss, loss_dict


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss.

    Extension of InfoNCE that leverages label information,
    treating all samples with the same label as positives.

    Args:
        temperature: Temperature parameter
    """

    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temperature = temperature

    def forward(
            self,
            embeddings: torch.Tensor,
            labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute supervised contrastive loss.

        Args:
            embeddings: Embeddings (batch_size, emb_dim)
            labels: Labels (batch_size,)

        Returns:
            Loss value
        """
        batch_size = embeddings.size(0)

        # Compute similarity matrix
        similarity = torch.matmul(embeddings, embeddings.T) / self.temperature

        # Create mask for positive pairs (same label)
        labels = labels.view(-1, 1)
        mask_positive = (labels == labels.T).float()

        # Remove diagonal (self-similarity)
        mask_positive = mask_positive - torch.eye(batch_size, device=embeddings.device)

        # Compute log-sum-exp for numerical stability
        exp_sim = torch.exp(similarity)
        log_prob = similarity - torch.log(exp_sim.sum(dim=1, keepdim=True))

        # Compute mean log-likelihood over positive pairs
        mean_log_prob_pos = (mask_positive * log_prob).sum(dim=1) / (mask_positive.sum(dim=1) + 1e-8)

        # Loss is negative log-likelihood
        loss = -mean_log_prob_pos.mean()

        return loss


def get_loss_function(loss_type: str, **kwargs) -> nn.Module:
    """Factory function to get loss function by name.

    Args:
        loss_type: Type of loss ('infonce', 'triplet', 'cross_modal', 'combined', 'supcon')
        **kwargs: Additional arguments for loss function

    Returns:
        Loss function module

    Raises:
        ValueError: If loss_type is not recognized
    """
    loss_functions = {
        'infonce': InfoNCELoss,
        'in_batch': InBatchNegativesLoss,
        'triplet': TripletLoss,
        'cross_modal': CrossModalContrastiveLoss,
        'graph_reg': GraphLaplacianRegularization,
        'combined': CombinedLoss,
        'supcon': SupConLoss
    }

    if loss_type not in loss_functions:
        raise ValueError(f"Unknown loss type: {loss_type}. Available: {list(loss_functions.keys())}")

    return loss_functions[loss_type](**kwargs)
