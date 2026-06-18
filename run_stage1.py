"""
RD-Embed - Stage 1 (ontology-aware contrastive encoder).

Stage 1 is a contrastive encoder built on top of MedEmbed-large-v0.1. It maps any
piece of biomedical text (a disease description, an HPO term, a free-text query)
into a shared 512-dim space where semantically related entities are close.

Requirements:
  - Stage 1 checkpoint - set under model.checkpoint in your configuration file (see resources/stage1_config.json)
  - The MedEmbed-large-v0.1 base model (local dir or HF id) - set under model.base_model in your configuration file (see resources/stage1_config.json)
"""
import json
import sys
from pathlib import Path

from utils import get_device

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from model.stage1_contrastive import load_stage1_model, RareDisEmbedStage1

def load(config_file) -> RareDisEmbedStage1:
    config = json.load(open(config_file))

    model = load_stage1_model(config['model']['checkpoint'], config['model'], device=get_device())
    model.to(get_device())
    model.device_name = get_device()
    model.eval()
    return model


def main():
    config_file = '<PATH TO STAGE 1 CONFIG FILE>'

    model = load(config_file)

    # A free-text clinical query and a few candidate disease descriptions.
    query = "Child with episodic muscle weakness, ptosis, and fatigability worse in the evening."
    diseases = {
        "Myasthenia gravis": "Autoimmune disorder of the neuromuscular junction causing "
                             "fluctuating muscle weakness and fatigability, often with ptosis.",
        "Duchenne muscular dystrophy": "X-linked progressive muscle degeneration with calf "
                                       "pseudohypertrophy and elevated creatine kinase.",
        "Cystic fibrosis": "Autosomal recessive disorder affecting the lungs and pancreas "
                           "with thick mucus secretions and chronic respiratory infections.",
    }

    labels = list(diseases.keys())
    # encode() returns an (N, 512) L2-normalized tensor.
    q_emb = model.encode([query])  # (1, 512)
    d_emb = model.encode(list(diseases.values()))  # (3, 512)

    # Cosine similarity == dot product (embeddings are already normalized).
    sims = (q_emb @ d_emb.T).squeeze(0)
    ranking = sorted(zip(labels, sims.tolist()), key=lambda x: x[1], reverse=True)

    print(f"\nDevice: {get_device()}  |  embedding dim: {q_emb.shape[1]}")
    print(f"\nQuery: {query}\n")
    print("Ranked candidate diseases (cosine similarity):")
    for label, score in ranking:
        print(f"  {score:6.3f}  {label}")


if __name__ == "__main__":
    main()
