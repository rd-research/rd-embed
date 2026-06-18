# RD-Embed

RD-Embed is a rare-disease representation model that maps clinical narratives, HPO phenotype profiles, SNOMED-CT codes, and disease/gene descriptions into a shared 512-dimensional embedding space, enabling diagnosis retrieval, gene prioritization, differential ranking, and phenotype inference by simple cosine similarity. It is built in three progressive stages on top of MedEmbed-large-v0.1: **Stage 1** applies ontology-aware contrastive learning over HPO, OMIM, and Orphanet to align entities with biomedical structure; **Stage 2** aligns a GatorTron clinical-text encoder (with an optional SNOMED-CT bridge) to the Stage 1 entity space so that free-text and EHR notes can be matched against curated disease and gene concepts; and **Stage 3** applies a Heterogeneous Graph Transformer (HGT) over the disease–phenotype–gene knowledge graph to refine embeddings with multi-hop relational context. The released checkpoints expose each configuration individually: Stage 1, HGT (to produce Stage 3 from Stage 1 + HGT), Stage 2, and the Stage 2+3 aligned (Stage 2 + HGT) model.

Across seven evaluations spanning eleven clinical corpora, RD-Embed substantially outperforms general biomedical language models. Full details on the evaluation protocol and results are provided in the paper. The model stages are complementary: Stage 1+3 is best for graph-based reasoning (diagnosis, gene ID, zero-shot transfer), while Stage 1's linear space is better for incremental phenotype aggregation - so model choice is task-dependent.

## Pre-requisites
* Model checkpoints: https://huggingface.co/tudorgroza/rd-embed
* SNOMED embeddings: https://huggingface.co/tudorgroza/rd-embed (under cache)
* Stage 3 cache: https://huggingface.co/tudorgroza/rd-embed (under cache)

## Stage 1
* Config example: `resources/stage1_config.json`
  * Requires:
    * Stage 1 checkpoint (`checkpoint`): path to Stage 1 model checkpoint
    * Base model (`base_model`): `abhinand/MedEmbed-large-v0.1`
* Script: `run_stage1.py`
  * Fill in `config_file` with the path to the Stage 1 config file

## Stage 2
* Config example: `resources/stage2_config.json`
  * Requires:
    * Stage 1 checkpoint (`stage1_checkpoint`): path to Stage 1 model checkpoint
    * Stage 2 checkpoint (`stage2_checkpoint`): path to Stage 1 model checkpoint
    * Stage 1 base model (`stage1_model`/`base_model`): `abhinand/MedEmbed-large-v0.1`
    * Stage 2 base model (`model`/`clinical_model`): `UFNLP/gatortron-base`
    * SNOMED embeddings (`snomed`/`snomed_embeddings_path`): https://huggingface.co/tudorgroza/rd-embed (under cache)
* Script: `run_stage2.py`
  * Fill in `config_file` with the path to the Stage 2 config file

## Stage 3
* Config example: `resources/stage3_config.json`
  * Requires:
    * Stage 3 / HGT checkpoint (`model`/`checkpoint`): path to HGT checkpoint
    * Stage 2 cache (`model`/`cache_path`): https://huggingface.co/tudorgroza/rd-embed (under cache)
* Script: `run_stage3.py`
  * Fill in `stage1_config_file` with the path to the Stage 1 config file
  * Fill in `stage3_config_file` with the path to the Stage 3 config file

## Citation
```bibtex
@article{groza2026rdembed,
  title={RD-Embed: Unified representations of rare-disease knowledge from clinical records},
  author={Tudor Groza and Freddie Tan and  Noah Tian Run Lim and Maheshwaran Windersalam Shanmugasundar and Jhanvi Kappaganthu and Jane Andrea Lieviant and Neerja Karnani and Haichao Chen and Tien Y Wong and Saumya Shekhar Jamuar},
  journal={medRxiv},
  pages={2026.04. 02.26350083},
  year={2026},
  doi={https://doi.org/10.64898/2026.04.02.26350083}
}
```
