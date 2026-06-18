#!/usr/bin/env python3
"""
RareDis-Embed — Stage 1 + 3 (HGT graph-enhanced embeddings).

Minimal, self-contained example that loads Stage 1 + the Stage 3 Heterogeneous
Graph Transformer (HGT) and produces graph-enhanced disease embeddings, then
ranks diseases against a free-text query.

How it works:
  - Stage 1 (frozen) provides the initial node features for every node in the
    rare-disease knowledge graph (disease / phenotype / gene / ...).
  - The Stage 3 HGT refines those features by message-passing over the graph.
  - At query time the query text is encoded with Stage 1 (the query is not a
    graph node), and compared against the HGT-enhanced *disease* embeddings.

The cache MUST have been built with the same Stage 1 checkpoint used here.
"""
import json
import pickle
import sys
from pathlib import Path

import torch

from utils import get_device

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from model.stage3_hgt import RareDisEmbedStage3HGT


def load_graph(cache_path: str):
    """Load the precomputed graph from stage3_cache.pkl.

    Returns node_types, edge_types, edge_index_dict, node_ids_by_type, x_dict.
    `x_dict` holds the Stage-1 node features; row order per type matches
    `node_ids_by_type`.
    """
    with open(cache_path, "rb") as f:
        cache = pickle.load(f)
    return (
        cache["node_types"],
        cache["edge_types"],
        cache["edge_index_dict"],
        cache["node_ids_by_type"],
        cache["x_dict"],
    )


def main():
    stage1_config_file = '<PATH TO STAGE 1 CONFIG FILE>'
    stage3_config_file = '<PATH TO STAGE 3 CONFIG FILE>'

    stage1_config = json.load(open(stage1_config_file))
    stage3_config = json.load(open(stage3_config_file))

    node_types, edge_types, edge_index_dict, node_ids_by_type, x_dict = load_graph(stage3_config['model']['cache_path'])

    # Loads frozen Stage 1 + the HGT layers, in eval mode.
    model = RareDisEmbedStage3HGT.load_from_checkpoint(
        stage1_checkpoint=stage1_config['model']['checkpoint'],
        stage3_checkpoint=stage3_config['model']['checkpoint'],
        node_types=node_types,
        edge_types=edge_types,
        stage1_config=stage1_config['model'],
        stage3_config=stage3_config['model'],
    )
    model.to(get_device())
    model.eval()

    # Graph-enhance ALL node embeddings, then take the disease nodes.
    x_dict = {k: v.to(get_device()) for k, v in x_dict.items()}
    edge_index_dict = {k: v.to(get_device()) for k, v in edge_index_dict.items()}
    with torch.no_grad():
        enhanced = model.forward(x_dict, edge_index_dict)
    disease_emb = enhanced["disease"]  # (num_diseases, 512)
    disease_ids = node_ids_by_type["disease"]  # row i -> disease_ids[i]

    # Encode a free-text query with Stage 1 (queries are not graph nodes).
    query = "Child with episodic muscle weakness, ptosis, and fatigability worse in the evening."
    q_emb = model.text_encoder.encode([query]).to(get_device())  # (1, 512)

    sims = (q_emb @ disease_emb.T).squeeze(0)  # (num_diseases,)
    topk = torch.topk(sims, k=10)

    print(f"\nDevice: {get_device()}  |  diseases in graph: {len(disease_ids):,}  |  dim: {disease_emb.shape[1]}")
    print(f"\nQuery: {query}\n")
    print("Top-10 disease nodes (graph-enhanced, cosine similarity):")
    for score, idx in zip(topk.values.tolist(), topk.indices.tolist()):
        print(f"  {score:6.3f}  {disease_ids[idx]}")


if __name__ == "__main__":
    main()
