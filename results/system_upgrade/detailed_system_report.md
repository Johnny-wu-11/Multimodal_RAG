# Multimodal RAG System Upgrade Report

## 1. Scope

This report documents the current project pipeline, the system upgrades completed in this round, the latest direct-fixed rerun results, and the remaining limitations. The goal of this round was not to rebuild the whole system, but to patch the main weakness in the deployed retrieval stack: factual text questions.

## 2. Pipeline Overview

### 2.1 Data preparation

- PDFs are parsed into Markdown and image assets through the existing `marker_output/` pipeline.
- Evaluation questions come from `annotation_set.json` / `annotation_set_v2.json`.
- Current evaluation scale remains 30 questions across 16 papers.

### 2.2 Retrieval databases

- `text_db`: structured text chunks with section metadata.
- `image_db`: image embeddings fused with local textual context.
- `table_db`: table summary embeddings.
- `text_db_fixed512`: fixed-window text-only collection, previously used only as a baseline.

### 2.3 Routing

- `fixed_fusion`: always queries all modalities.
- `rule_only`: routes by question type using hand-written rules.
- `router_fallback`: routes when confidence is sufficient, otherwise falls back.

### 2.4 Graph expansion

- Cross-page questions can trigger 1-hop graph expansion on top of vector retrieval.
- Edge types remain `same_section`, `caption_binding`, and `cross_ref`.

### 2.5 E2E generation

- Retrieved evidence is concatenated as context.
- Azure OpenAI is used for answer generation and LLM-as-Judge scoring.
- Fresh upgraded-stack E2E loaded from `e2e_evaluation_report.csv`.

## 3. Problems Identified Before This Upgrade

### 3.1 Fact retrieval was the main retrieval failure

- Old routed `fact` Recall@10 was `0.00%`.
- The text-factual route did not actually use the strongest text-only collection.

### 3.2 The strong text baseline was disconnected from the main system

- `text_db_fixed512` performed much better on factual text retrieval, but was not used by the routed stack.
- The main stack still queried `text_db` for factual questions.

### 3.3 Fallback behavior diluted routed gains

- The old text-factual confidence was too low, so many factual questions fell back to fixed fusion.

### 3.4 E2E stayed low because retrieval quality stayed low

- Existing E2E average score is `2.67 / 5.0`.
- By type: Fact `2.50`, Visual `2.75`, Table `3.86`, Cross-page `1.57`.
- This shows the main bottleneck is upstream evidence recall, not only generation.

## 4. System Changes Completed In This Round

### 4.1 Added a fixed-text bridge into the live system

- New module: `text_hybrid_support.py`
- Function: map `text_db_fixed512` hits back onto structured `text_db` chunk ids.
- Effect: the strong fixed-window text retrieval can now help the routed system without breaking current gold chunk evaluation format.

### 4.2 Strengthened text-factual routing

- `query_router.py` now gives text-factual questions higher rule confidence.
- `text-factual` route now uses `text_db_fixed512` plus the structured text collection.
- `fixed-fusion` also now carries the stronger text branch configuration.

### 4.3 Unified evaluation scripts around the same retrieval stack

- Updated: `run_rq2_router_eval.py`
- Updated: `run_router_eda.py`
- Updated: `run_my_e2e_eval.py`
- Updated: `build_eval_subset_collections.py`
- Result: RQ2, Router EDA, and E2E now share the upgraded retrieval stack instead of silently diverging.

### 4.4 Made the encoder path more robust for GPU reruns

- Added `model_loader.py`
- The evaluation stack now prefers the local Jina CLIP snapshot under `.cache/huggingface/`
- The encoder runs on GPU when `cuda` is available

## 5. Latest Experimental Results

### 5.1 RQ1 baseline comparison (validated existing result)

- `text_fixed512` overall Recall@10: 51.39%
- `structured_multimodal` overall Recall@10: 33.33%
- Old fact contrast:
  - `text_fixed512` fact Recall@10: 87.50%
  - `structured_multimodal` fact Recall@10: 0.00%

This was the original evidence that the factual text branch was the system bottleneck.

### 5.2 RQ2 direct-fixed rerun (latest current result)

- `fixed_fusion` overall Recall@10: 33.33%
- `rule_only` overall Recall@10: 56.67%
- `router_fallback` overall Recall@10: 56.67%
- `rule_only` / `router_fallback` route accuracy: 96.67%

Per-type routed Recall@10:

| Type | Routed Recall@10 |
| --- | --- |
| Fact | 25.00% |
| Visual | 87.50% |
| Table | 71.43% |
| Cross-page | 42.86% |

Important conclusion:

- Fact is no longer `0.00%`
- It is now `25.00%`
- The system moved from `0 / 8` fact hits to `2 / 8`

### 5.3 Router EDA direct-fixed rerun (latest current result)

- Baseline average Recall@10: 33.33%
- Router average Recall@10: 56.67%
- Router+Graph average Recall@10: 56.67%
- Fallback trigger rate: 0.00%
- Cross-page graph usage: 50.00%

Interpretation:

- The upgraded text branch and stronger routing rules are already enough to improve overall routed retrieval.
- Graph expansion is active, but this simple rerun still shows no top-line gain over vector routing.

### 5.4 RQ3 graph result (validated existing result)

- Vector only Recall@10: 35.71%
- 1-hop Recall@10: 35.71%
- 2-hop MRR@10: 0.4405
- Graph used rate (1-hop): 85.71%

Current interpretation:

- The graph is active.
- Automatic edges still do not lift top-line recall.
- Better edge quality is still required.

## 6. Why E2E Score Is Still Low

The main reason is that end-to-end answer quality is dominated by retrieval quality.

### 6.1 Fact questions still under-retrieve

- Even after this upgrade, fact Recall@10 is only `25.00%`
- Existing E2E fact score remains `2.50 / 5.0`

This means the generator often still does not see the gold factual sentence.

### 6.2 Cross-page improvement has not yet become answer-quality improvement

- Graph expansion is being used
- But the current graph still does not improve top-line retrieval metrics
- Therefore E2E cross-page answer quality remains constrained

### 6.3 The generator is not the first bottleneck

- Table questions already score much better in E2E (`3.86 / 5.0`)
- This suggests the model can answer reasonably well when the evidence is retrieved clearly
- Therefore the larger issue is evidence recall and evidence quality, not just generation prompt quality

## 7. Remaining Gaps

### 7.1 Fact retrieval is improved, but still weak

- Current routed fact Recall@10 is only 25.00%
- The bridge from fixed-window chunks to structured chunk ids still loses some evidence alignment

### 7.2 Graph quality remains mostly automatic

- Current edges are still dominated by automatic construction
- Manual graph annotations have not yet been fully added

### 7.3 E2E has not been fully rerun after the retrieval upgrade

- The retrieval stack has been upgraded
- The E2E script has been updated
- But a fresh full E2E score with the upgraded stack is still pending

## 8. Deliverables Generated In This Round

- Updated routed retrieval stack with hybrid factual text support
- Updated Router EDA direct-fixed rerun
- Updated RQ2 direct-fixed rerun
- New EDA figure folder under `results/system_upgrade/eda_figures/`
- This detailed report for documentation and PPT updates
