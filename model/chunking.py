"""
Chunk-aware tokenization and embedding aggregation helpers.

These utilities let us split long texts into overlapping chunks, encode each
chunk, and merge the resulting embeddings with a normalized mean. They are
used to preserve information beyond the 512-token limit of SapBERT/BERT
without changing downstream code paths.
"""
import os
import sys
from typing import Dict, List, Tuple

import torch
from transformers import PreTrainedTokenizer
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def resolve_max_length(tokenizer: PreTrainedTokenizer, max_length: int) -> int:
    """
    Clamp max_length to the tokenizer's supported limit when available.
    """
    model_max = getattr(tokenizer, "model_max_length", None)
    if model_max is None:
        return max_length
    # Some tokenizers use very large sentinel values for "no limit".
    if model_max > 1_000_000:
        return max_length
    return min(max_length, model_max)


def tokenize_with_overflow(
    tokenizer: PreTrainedTokenizer,
    texts: List[str],
    max_length: int,
    overlap_ratio: float = 0.25,
) -> Tuple[Dict[str, torch.Tensor], List[int]]:
    """
    Tokenize with sliding windows to keep content beyond max_length.

    Returns padded tensors for all chunks and a list of chunk counts per
    original text.
    """
    max_length = resolve_max_length(tokenizer, max_length)
    overlap = int(max_length * overlap_ratio)
    stride = max(1, overlap)

    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_overflowing_tokens=True,
        stride=stride,
        return_attention_mask=True,
        return_tensors="pt",
    )

    mapping = encoded.pop("overflow_to_sample_mapping")
    if torch.is_tensor(mapping):
        mapping = mapping.tolist()
    # Each encoded sequence corresponds to one mapping entry
    chunk_counts = [0 for _ in texts]
    for idx in mapping:
        chunk_counts[idx] += 1

    return encoded, chunk_counts


def aggregate_embeddings_by_counts(
    embeddings: torch.Tensor,
    counts: List[int],
    normalize: bool = True,
) -> torch.Tensor:
    """
    Merge chunk embeddings back to per-text embeddings via mean pooling.
    """
    if not counts:
        return embeddings

    aggregates: List[torch.Tensor] = []
    offset = 0
    for count in counts:
        if count == 0:
            aggregates.append(torch.zeros_like(embeddings[0]))
            continue
        span = embeddings[offset:offset + count]
        mean = span.mean(dim=0)
        if normalize:
            mean = torch.nn.functional.normalize(mean, p=2, dim=0, eps=1e-12)
        aggregates.append(mean)
        offset += count

    return torch.stack(aggregates, dim=0)
