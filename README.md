# Multimodal RAG for Complex PDFs

This repository contains a **minimal submission** of our course project on multimodal retrieval-augmented generation for complex academic PDFs.

The project studies three linked questions:

1. whether multimodal retrieval improves over text-only retrieval,
2. whether **query-aware routing** outperforms fixed fusion,
3. whether a lightweight **cross-page evidence graph** helps cross-page questions.

## Repository Scope

This GitHub version is intentionally minimized. It keeps:

- core source code for parsing, indexing, routing, graph construction, retrieval, and evaluation,
- the final evaluation annotation set,
- compact experiment outputs and EDA figures,
- report-ready markdown documentation.

It does **not** include:

- local virtual environments,
- Hugging Face cache,
- the full `rag_database/`,
- the full `marker_output/`,
- raw PDFs and other large intermediate artifacts.

These large assets were excluded to keep the submission lightweight and GitHub-friendly.

## Main Files

### Core pipeline

- `build_text_db.py`
- `build_text_db_fixed.py`
- `build_table_db.py`
- `build_image_db_jina.py`
- `build_evidence_graph.py`
- `graph_retriever.py`
- `text_hybrid_support.py`
- `query_router.py`
- `model_loader.py`

### Evaluation scripts

- `run_rq1_baseline.py`
- `run_rq2_router_eval.py`
- `run_graph_ablation.py`
- `run_router_eda.py`
- `run_my_e2e_eval.py`

### Data and annotations

- `annotation_set.json`
- `manual_graph_annotations.json`
- `manual_chunk_metadata.example.json`

### Compact outputs included

- `results/minimal_closure/rq1/rq1_summary.json`
- `results/minimal_closure/rq3/rq3_summary.json`
- `results/system_upgrade/rq2_direct_fixed/rq2_summary.json`
- `results/system_upgrade/e2e_direct_fixed/e2e_evaluation_report.csv`
- `results/eda_analysis_pack/`
- `results/report_sections_3_4_5.md`

## Latest Headline Results

- RQ1 multimodal ablation:
  - all-modality recall: `0.733`
  - text-only recall: `0.333`
- RQ2 routing:
  - fixed fusion Recall@10: `33.33%`
  - routed Recall@10: `56.67%`
  - fact Recall@10 after the strengthened text route: `25.00%`
- RQ3 graph:
  - graph used rate: `85.71%`
  - one-hop graph expansion is active but does not yet improve top-line recall
- End-to-end evaluation:
  - overall LLM-as-Judge score: `2.67 / 5.0`

## Reproducibility Notes

The original project was developed with local data stores and prebuilt vector databases. To fully rerun the pipeline, the omitted assets need to be restored locally:

- `rag_database/`
- `marker_output/`
- optional raw PDF collection

Once these assets are available, the included scripts can be used to rebuild and evaluate the system.
