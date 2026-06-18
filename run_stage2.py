#!/usr/bin/env python3
"""
RareDis-Embed — Stage 2 (clinical-text alignment).

Minimal, self-contained example that loads the Stage 2 dual encoder and embeds
clinical narratives (and, optionally, SNOMED codes) into the Stage 1 entity
space.

Architecture:
  - clinical encoder: GatorTron, trained to map free clinical text into the
    Stage 1 (entity) space.
  - entity encoder: the frozen Stage 1 model (encodes disease descriptions).
  - SNOMED bridge: a small projection that maps RD-anchored SNOMED concept
    embeddings into the same space (optional; needs the SNOMED embedding dict).

NOTE: GatorTron is distributed as an fp16 checkpoint. Pin `transformers<5`
(4.x upcasts it to fp32); transformers 5.x preserves fp16 and breaks the
fp32 projection head with a "Half vs Float" dtype error.
"""
import json
import pickle
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from utils import get_device
from model.stage2_clinical import load_stage2_model, RareDisEmbedStage2


def load(config) -> RareDisEmbedStage2:

    model = load_stage2_model(
        checkpoint_path=config['stage2_checkpoint'],
        stage1_checkpoint=config['stage1_checkpoint'],
        stage1_config=config['stage1_model'],
        device=get_device(),
        clinical_model_override=config['model']['clinical_model'],
    )
    model.eval()
    return model


def main():
    config_file = '<PATH TO STAGE 2 CONFIG FILE>'
    config = json.load(open(config_file))

    model = load(config)

    # A clinical narrative query, ranked against candidate disease descriptions.
    query = ("The patient is a 7-year-old boy with drooping eyelids that worsen through the day, "
             "double vision, and limb weakness that improves after rest.")
    diseases = {
        "Myasthenia gravis": "Autoimmune disorder of the neuromuscular junction causing "
                             "fluctuating muscle weakness and fatigability, often with ptosis.",
        "Duchenne muscular dystrophy": "X-linked progressive muscle degeneration with calf "
                                       "pseudohypertrophy and elevated creatine kinase.",
        "Cystic fibrosis": "Autosomal recessive disorder affecting the lungs and pancreas "
                           "with thick mucus secretions and chronic respiratory infections.",
    }
    labels = list(diseases.keys())

    # Clinical text goes through the GatorTron branch; disease descriptions go
    # through the frozen Stage 1 (entity) branch. Both land in the same space.
    q_emb = model.encode_clinical_text([query])  # (1, 512)
    d_emb = model.encode_entities(list(diseases.values()))  # (3, 512)

    sims = (q_emb.to(get_device()) @ d_emb.to(get_device()).T).squeeze(0)
    ranking = sorted(zip(labels, sims.tolist()), key=lambda x: x[1], reverse=True)

    print(f"\nDevice: {get_device()}  |  clinical encoder: {config['model']['clinical_model']}  |  dim: {q_emb.shape[1]}")
    print(f"\nClinical query: {query}\n")
    print("Ranked candidate diseases (cosine similarity):")
    for label, score in ranking:
        print(f"  {score:6.3f}  {label}")

    # --- Optional: SNOMED codes via the bridge encoder -----------------------
    if model.snomed_encoder is not None and Path(config['snomed']['snomed_embeddings_path']).exists():
        with open(config['snomed']['snomed_embeddings_path'], 'rb') as f:
            snomed_embeddings_data = pickle.load(f)
        snomed_embeddings = snomed_embeddings_data['snomed_embeddings']

        # The SAME myasthenia presentation as the text query, but expressed as
        # SNOMED CT concepts. Multiple codes are mean-pooled into one query
        # vector. (Codes absent from the embedding set are skipped.)
        snomed_query = {
            "Ptosis": "SCTID:11934000",
            "Diplopia": "SCTID:24982008",
            "Fatigable weakness": "SCTID:80449002",
            "Ophthalmoplegia": "SCTID:16110005",
        }
        codes = [c for c in snomed_query.values() if c in snomed_embeddings]
        missing = [n for n, c in snomed_query.items() if c not in snomed_embeddings]
        if missing:
            print(f"\n(Note: {len(missing)} demo code(s) absent from this embedding set: {missing})")

        if codes:
            s_emb = model.snomed_encoder.encode_snomed_codes(codes, snomed_embeddings)  # (1, 512)
            s_sims = (s_emb.to(get_device()) @ d_emb.to(get_device()).T).squeeze(0)
            s_ranking = sorted(zip(labels, s_sims.tolist()), key=lambda x: x[1], reverse=True)
            print("\nSNOMED-code query: " + ", ".join(f"{n} ({c})" for n, c in snomed_query.items()))
            print("Ranked candidate diseases (cosine similarity) -- no free text used:")
            for label, score in s_ranking:
                print(f"  {score:6.3f}  {label}")
        else:
            print("\n(SNOMED demo skipped: none of the demo codes are in this embedding set.)")
    else:
        print("\n(SNOMED bridge demo skipped: no SNOMED encoder in checkpoint or no embedding dict.)")



if __name__ == "__main__":
    main()
