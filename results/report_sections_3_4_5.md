# 3 Task Formulation and Data Construction

## 3.1 Task Formulation

This project studies multimodal retrieval-augmented generation for complex academic PDFs, where the evidence needed to answer a question may be distributed across running text, figures, tables, and cross-page references. Unlike plain-text RAG settings [7], our target task requires the system to retrieve evidence from multiple modalities and, in some cases, to connect evidence scattered across different pages before answer generation.

Formally, given a user question \(q\) and a parsed document corpus \(D\), the system must produce a ranked evidence set \(E = \{e_1, e_2, \dots, e_k\}\) that maximizes answerability under multimodal constraints. We define four question families that correspond to the retrieval demands observed in the corpus:

1. **Text-factual** questions, which primarily require sentence-level textual evidence.
2. **Visual-chart** questions, which depend on figures, diagrams, or visual content.
3. **Table-lookup** questions, which require table summaries or direct tabular evidence.
4. **Cross-page** questions, which require evidence aggregation across multiple pages or multiple modalities.

The research agenda is organized around three questions. RQ1 examines whether multimodal evidence improves retrieval over text-only retrieval on multimodal questions. RQ2 evaluates whether query-aware routing outperforms fixed fusion across heterogeneous question types. RQ3 tests whether one-hop evidence-graph expansion yields measurable gains for cross-page retrieval. This formulation keeps the project focused on evidence retrieval quality first, because the end-to-end answer quality is downstream of evidence recall.

## 3.2 Data Sources and Their Roles

The project uses a document corpus of **50 academic PDFs** parsed into structured multimodal artifacts. The raw PDFs are converted into text blocks, page-level visual assets, captions, and tables through the existing parsing pipeline. These parsed artifacts are then indexed into three persistent vector stores implemented in ChromaDB [9]:

- `text_db`, which stores structured text chunks with document metadata;
- `image_db`, which stores image evidence together with local textual context;
- `table_db`, which stores cleaned table summaries for retrieval.

In addition, the system maintains a `text_db_fixed512` store as a strong text-only retrieval branch. This store preserves fixed-window textual context and is useful for factual questions where dense retrieval on small structured chunks is unstable. The unified retrieval stack uses a CLIP-style multimodal encoder [8] together with dense vector search in ChromaDB [9].

The supervision signal for evaluation comes from the manually curated annotation set. The final evaluation version contains **30 questions across 16 papers**, each associated with a reference answer and one or more gold evidence chunks. The annotation file also assigns each question to one of the four intended retrieval routes. Finally, the cross-page evidence graph is constructed from the same parsed assets and vector-store metadata, and is implemented in NetworkX [10].

## 3.3 Unified Data Schema

To keep retrieval, routing, and graph expansion compatible, all evidence units are normalized into a unified schema. Each evidence item is represented by a document identifier and a metadata record containing at least the following fields:

- `doc_id`: unique identifier of the evidence unit;
- `modality`: text, image, table, or fixed text window;
- `source_paper`: source PDF or paper identifier;
- `page_num`: page number when available;
- `section_path`: section path for structured text units;
- `caption`: nearby caption text for figures or tables when available;
- `content`: the actual text chunk, image context summary, or table summary.

This schema supports three important operations. First, it allows all retrieved items to be reranked in a common identifier space. Second, it enables route-specific retrieval policies while preserving consistent metadata. Third, it supports graph construction over multimodal nodes, where edges can be defined on top of shared metadata such as section membership, caption linkage, and explicit references.

For graph retrieval, the same schema is extended with edge records. The final graph uses three edge types:

- `caption_binding`, which links visual or tabular nodes to nearby caption text;
- `same_section`, which links evidence units appearing in the same section;
- `cross_ref`, which captures explicit figure or table references across pages.

This unified schema is important because the project is not a collection of disconnected baselines. Instead, all retrieval branches, graph nodes, and evaluation annotations are anchored to the same document-level representation.

## 3.4 Hard Subset Construction

The final evaluation set is intentionally small but difficult. Rather than constructing a large benchmark-like dataset, the project focuses on a **hard subset** of questions designed to stress the proposed routing and graph mechanisms. The subset contains:

- 8 fact questions,
- 8 visual questions,
- 7 table questions, and
- 7 cross-page questions.

This split was designed to ensure that the evaluation does not collapse into a simple text-only setting. In particular, the cross-page questions were selected to require evidence composition across pages or modalities, while the visual and table questions force the system to retrieve non-textual evidence. The fact questions were also kept because they expose the main weakness of the current structured multimodal system: factual sentence retrieval remains substantially harder than table or image retrieval.

The hard subset design is conceptually aligned with the motivation of multimodal document QA benchmarks such as DocVQA [4], SlideVQA [6], and MMLongBench-Doc [5], but it remains project-scale rather than benchmark-scale. This is an important design choice: the goal of the project is experimental closure and interpretable diagnosis, not large-scale public benchmark construction.

## 3.5 Data Usage Principles and Evaluation Protocol

The project follows a strict separation between document indexing, retrieval evaluation, and end-to-end generation evaluation. The evaluation questions are not used to train a learned router or a retriever. Instead, the main comparison is between deterministic system configurations:

1. **Fixed fusion**, which always retrieves across the same stores;
2. **Rule-only routing**, which sends each question to a route-specific retrieval policy;
3. **Router + fallback**, which allows a confidence-based fallback to fixed fusion;
4. **Router + graph**, which applies one-hop graph expansion for cross-page questions.

Retrieval evaluation uses Recall@10, Hit@10, and MRR@10. Route quality is measured through route accuracy and fallback rate. End-to-end answer quality is measured with an LLM-as-Judge protocol, where the generated answer is scored against the reference answer on a five-point scale. This layered protocol is deliberate: it allows us to distinguish between failures caused by retrieval and failures caused by downstream answer generation.

The factual branch is evaluated carefully because it is the easiest place where modality-specific retrieval can be overstated. For this reason, the project keeps both the structured text branch and the fixed-window text branch visible in the analysis, rather than hiding them inside a single black-box multimodal score.

## 3.6 Exploratory Data Analysis

The exploratory analysis reveals a highly asymmetric retrieval landscape. The parsed corpus contains **540 image evidence units** and **269 table summaries**, which makes it suitable for multimodal retrieval experiments rather than for plain textual QA only. The evidence graph further contains **300 caption-binding edges**, **2,160 same-section edges**, and **416 cross-reference edges**, showing that cross-page structure is abundant even in a relatively small academic subset.

The first major observation is that multimodality matters. In the RQ1 ablation on multimodal questions, the all-modality setting reaches a Recall of **0.733**, while text-only retrieval reaches **0.333**. This indicates that the corpus genuinely contains questions where the answer cannot be recovered reliably from text alone.

The second observation is that routing is helpful but uneven. With route-specific retrieval, overall Recall@10 increases from **33.33%** to **56.67%**, but the gain is not uniform across question types. Visual and table questions respond well to routing, while fact questions remain much weaker.

The third observation is that the graph is active but noisy. One-hop expansion is triggered on **85.71%** of cross-page questions and introduces an average of **7.57** graph candidates per query. However, graph usage does not automatically translate into recall improvement, suggesting that edge quality, not graph availability, is the dominant bottleneck.

Taken together, the EDA justifies the project design. The corpus is sufficiently multimodal to require route-aware retrieval, sufficiently structured to support graph construction, and sufficiently difficult to reveal the gap between retrieval functionality and true retrieval quality.

![Figure 3.1. Overall retrieval trend across baseline, routed retrieval, and graph-augmented retrieval.](report_figures/router_eda_overall_direct_fixed.png)

**Figure 3.1.** Overall retrieval trend across baseline, routed retrieval, and graph-augmented retrieval.

This figure provides a compact summary of the exploratory findings. The routed system clearly outperforms the fixed-fusion baseline in Recall@10 and MRR@10, while the graph-augmented setting remains close to the routed setting. The visual pattern already suggests the central narrative that will later be confirmed in the experiments: routing yields the main gain, whereas graph augmentation is operational but not yet strong enough to produce additional top-line improvements.

# 4 Method

## 4.1 Overview

The proposed system is a modular multimodal RAG pipeline with three online decision stages: query routing, retrieval fusion, and optional graph expansion. The offline stage prepares multimodal evidence stores and graph assets; the online stage selects a retrieval strategy based on the query type and then fuses evidence for answer generation.

The method is intentionally lightweight. We do not train a large end-to-end model. Instead, we integrate existing components into a system that is easy to ablate and interpret. This is consistent with the project goal: to determine which retrieval-time decisions actually matter for complex PDF QA.

At a high level, the method contains five modules:

1. structured document parsing,
2. modality-specific vector indexing,
3. query-aware routing,
4. retrieval fusion and reranking, and
5. cross-page graph expansion for selected questions.

The end-to-end answer generator is placed after retrieval and is treated as a downstream consumer of the retrieved evidence rather than as the main source of improvement.

## 4.2 Unified Multimodal Encoder and Vector Stores

The retrieval backbone uses a unified CLIP-style multimodal embedding strategy [8] implemented through a dense encoder shared across text, image context, and table summaries. This design allows the system to keep a comparable representation space across modalities while still maintaining separate stores for retrieval efficiency.

The vector storage layer is implemented in ChromaDB [9]. Textual content is indexed in two forms:

- a **structured text store**, where chunks retain section and page metadata; and
- a **fixed-window text store**, where windows preserve stronger local context for factual retrieval.

This dual representation is important. Structured text is more compatible with graph metadata and routing, while fixed-window text is more robust for long factual sentences that are easy to break when chunked too aggressively. Image evidence is stored together with local textual context, and tables are stored as cleaned textual summaries suitable for dense retrieval.

This design is conceptually related to multimodal retrieval systems such as ColPali [1] and VisRAG [2], but our project emphasizes retrieval-time routing and graph augmentation rather than a single monolithic retrieval model.

## 4.3 Rule-First Query Router and Expert Decomposition

The router decomposes the retrieval problem into four expert routes: text-factual, visual-chart, table-lookup, and cross-page. Instead of learning a large classifier from scratch, the project adopts a rule-first strategy with optional fallback. This choice reflects two practical considerations. First, the evaluation set is small, so a heavily learned router would be difficult to justify. Second, interpretability is valuable because one of the main project outcomes is to identify which retrieval decisions are actually responsible for the gains.

Each route activates a different retrieval budget over the three modality stores. For example, visual-chart questions prioritize image-context retrieval, table-lookup questions prioritize table summaries, and cross-page questions enable a wider candidate set that can later be expanded through graph traversal. The text-factual route gives priority to the strengthened text branch, including the fixed-window text store.

The router therefore acts as a lightweight expert decomposition module: the experts are not separate neural models, but separate retrieval policies over the same multimodal index. This is a design choice grounded in the project scale and the observed bottlenecks in the corpus.

## 4.4 Retrieval-Augmented Fusion Module

Once the route is chosen, the system performs retrieval from the active stores and fuses the results through reciprocal rank fusion. This module aggregates evidence across modalities without requiring a single joint scorer for all evidence types. The fusion design is deliberately simple and robust: each modality contributes a ranked candidate list, and the final retrieval order is determined by rank-based accumulation.

For factual questions, the system additionally supports a bridge from fixed-window text hits back to the structured identifier space. This is necessary because the fixed-window branch is stronger for sentence-level factual evidence, while the structured identifier space remains the anchor for most metadata and evaluation annotations. In practice, this bridge is implemented through textual overlap alignment between fixed windows and structured chunks.

This fusion layer is the point where the advantages and limits of multimodal retrieval become visible. It allows visual and table evidence to enter the candidate pool efficiently, but it also makes clear that factual retrieval cannot be solved by fusion alone if the textual branch itself remains weak.

## 4.5 Cross-Page Evidence Graph Expansion

For cross-page questions, the system optionally expands retrieval results using a lightweight evidence graph built in NetworkX [10]. The graph uses the unified schema described in Section 3.3, and nodes correspond to evidence units from text, figures, and tables. Edges connect nodes through caption binding, section-level co-membership, and explicit cross-references.

Given a vector-retrieved seed set, the graph retriever performs one-hop expansion and assigns graph scores to newly reached candidates. These graph scores are then normalized and fused with vector scores. In the current implementation, graph retrieval is used conservatively: it is activated mainly for cross-page questions, and one-hop expansion is preferred over deeper traversal because two-hop expansion introduces additional noise.

The score fusion between vector retrieval and graph expansion is lightweight by design. It is intended to test whether cross-page structure is helpful under project-scale constraints, not to optimize a graph neural retrieval model end to end.

## 4.6 Design Objectives and System Rationale

The method is guided by three design objectives.

First, the system should be **modular and ablatable**. Every important claim in the project must be traceable to a specific module: multimodal indexing, query routing, or graph expansion. This is why the system is organized around explicit retrieval branches instead of one opaque joint model.

Second, the system should be **compatible with project-scale evaluation**. Because the held-out question set contains only 30 questions, the method prioritizes interpretability and controlled comparisons over large-scale training or over-parameterized architectures. A rule-first router is therefore more appropriate than a weakly supervised learned router at this stage.

Third, the system should be **retrieval-first rather than generation-first**. The experiments show that answer quality follows evidence recall. Therefore, the method prioritizes improvements in retrieval design, especially route-aware retrieval and better handling of cross-modal evidence, before attempting more sophisticated generation objectives.

This rationale also explains the current limitations. The text branch remains the main unresolved issue, and the graph is functional but not yet strong enough to produce measurable gains. These are not hidden weaknesses; they are explicit outputs of the system design and evaluation protocol.

# 5 Experiments

## 5.1 Experimental Setup

All experiments are conducted on the parsed 50-PDF academic corpus and the final 30-question evaluation set. The experiments are divided into three groups corresponding to the three research questions, followed by an end-to-end generation evaluation. The main compared settings are:

- text-only or modality ablations for RQ1,
- fixed fusion versus route-aware retrieval for RQ2,
- vector-only versus graph-augmented retrieval for RQ3.

The evaluation protocol follows the retrieval-first logic described earlier. We first measure retrieval metrics such as Recall@10, Hit@10, and MRR@10, then evaluate the answer generator through LLM-as-Judge scoring. This separation allows us to attribute gains and failures more precisely.

## 5.2 RQ1: Multimodal Ablation Results

RQ1 asks whether multimodal evidence improves retrieval on multimodal questions. The answer is yes. On the multimodal ablation subset shown in the final presentation, the all-modality setting reaches a Recall of **0.733**, while text-only retrieval reaches **0.333**. A text-plus-table setting also performs strongly at **0.667**, which indicates that structured non-textual evidence is a major contributor to retrieval success.

This result confirms the basic premise of the project. Complex academic PDFs are not simply long text documents. For many questions, the answer is actually stored in figures, captions, or table summaries. Therefore, a purely textual RAG design is structurally insufficient for this task.

![Figure 5.1. RQ1 multimodal ablation on multimodal questions.](report_figures/rq1_ablation_chart.png)

**Figure 5.1.** RQ1 multimodal ablation on multimodal questions.

The figure shows that retrieval quality increases substantially once multimodal evidence is introduced. The all-modality setting achieves the highest Recall, while text-only retrieval is much weaker. The strong performance of the text-plus-table condition further indicates that non-textual structured evidence is not merely auxiliary; it is often essential for successful retrieval in complex PDFs.

## 5.3 RQ2: Routing Core Results

RQ2 evaluates whether query-aware routing improves over fixed fusion. This is the clearest positive result of the project. On the final rerun, fixed fusion achieves **33.33% Recall@10**, while route-aware retrieval achieves **56.67% Recall@10**. Hit@10 and MRR also improve accordingly.

The gains are not equally distributed across question types. Visual and table questions benefit the most, while factual retrieval remains the weakest route. Even after the strengthened text branch, fact Recall@10 reaches only **25.00%**. This is important because it prevents overclaiming: routing is effective, but it does not eliminate the factual retrieval bottleneck.

Routing analysis provides an additional insight. Rule-only routing reaches **96.67%** route accuracy, showing that the main improvement comes from choosing appropriate retrieval paths for different query types. In other words, the core gain of RQ2 is not a complex learned fallback mechanism, but better route specialization.

![Figure 5.2. Per-type Recall@10 for fixed fusion and routed retrieval.](report_figures/rq2_per_type_recall_direct_fixed.png)

**Figure 5.2.** Per-type Recall@10 for fixed fusion and routed retrieval.

This figure makes the route specialization effect visible at the category level. Visual-chart questions show the largest gain, table-lookup remains strong, and cross-page retrieval improves moderately. The fact route also improves relative to the original zero-recall setting, but it remains the weakest branch. This supports a careful interpretation: routing is effective because different question types benefit from different retrieval policies, yet route selection alone cannot fully solve factual text retrieval.

![Figure 5.3. Overall RQ2 metrics under fixed fusion and routed retrieval.](report_figures/rq2_overall_metrics_direct_fixed.png)

**Figure 5.3.** Overall RQ2 metrics under fixed fusion and routed retrieval.

The overall metric view complements the per-type analysis. Routed retrieval improves not only Recall@10 but also Hit@10 and MRR@10, which means the correct evidence is retrieved more often and placed higher in the ranked list. This is a stronger result than a recall-only gain, because it indicates that routing improves both coverage and ranking quality.

## 5.4 RQ3: Evidence Graph Results

RQ3 evaluates whether one-hop evidence-graph expansion improves cross-page retrieval. The experiments show that the graph is active, but not yet beneficial in top-line metrics. One-hop expansion is triggered on **85.71%** of cross-page questions and introduces an average of **7.57** graph candidates per query, which confirms that the graph is functionally integrated into the retrieval pipeline.

However, this functional participation does not translate into higher recall. On the cross-page evaluation slice, vector-only retrieval and one-hop graph retrieval achieve the same Recall@10 and Hit@10, while two-hop expansion slightly lowers MRR. The interpretation is straightforward: the graph mechanism works, but the current automatically constructed edges are still too noisy to provide a measurable retrieval gain.

This is therefore a useful negative result. It shows that graph availability alone is insufficient. Edge quality matters more than graph presence.

![Figure 5.4. Hop ablation for cross-page graph expansion.](report_figures/rq3_hop_ablation_validated.png)

**Figure 5.4.** Hop ablation for cross-page graph expansion.

The figure shows that one-hop graph expansion and vector-only retrieval achieve nearly identical top-line performance, whereas two-hop expansion slightly degrades MRR. At the same time, the graph-used rate is high, which means the graph is not dormant. The main implication is that the current graph contributes additional candidates but does not yet contribute better candidates. This is why the project treats graph quality as an open engineering problem rather than claiming a positive graph gain prematurely.

## 5.5 End-to-End Answer Quality

The final end-to-end evaluation measures the quality of generated answers after retrieval and evidence fusion. The average LLM-as-Judge score is **2.67 / 5.0**. This score should not be interpreted in isolation. Its main value is that it confirms the retrieval diagnosis.

Table questions perform best, reaching approximately **3.86 / 5.0**, while fact and cross-page questions remain weaker. This pattern is consistent with the retrieval results: table evidence is relatively easy to recover once the retrieval route is correct, while factual retrieval remains unstable and cross-page reasoning depends on a graph that is active but still noisy.

The end-to-end experiment therefore supports the central claim of the paper: the main bottleneck in complex PDF QA is still evidence retrieval, especially for factual text and cross-page composition.

![Figure 5.5. End-to-end answer quality by question type.](report_figures/e2e_scores_by_type.png)

**Figure 5.5.** End-to-end answer quality by question type.

This figure shows the downstream consequence of the retrieval findings. Table questions receive the highest end-to-end scores because the retrieval pipeline can usually expose explicit tabular evidence clearly enough for answer generation. By contrast, fact and cross-page questions remain weak, which is consistent with the earlier retrieval analysis. In other words, the end-to-end evaluation does not contradict the retrieval results; it confirms them from the answer-quality side.

## 5.6 Discussion and Limitations

Three limitations remain central.

First, **factual retrieval is still weak**. Even with the strengthened text branch and route-aware retrieval, fact Recall@10 reaches only 25%. This suggests that the current dense text representation is still not strong enough for precise sentence-level factual evidence.

Second, **the graph is functional but not yet high-quality**. The evidence graph is clearly being used, but the automatically built edges do not improve retrieval metrics. This points to a graph-quality problem, not a graph-availability problem.

Third, **the evaluation set is still project-scale**. The 30-question held-out set is sufficient for controlled system diagnosis, but not for large-scale benchmark claims. Therefore, the right interpretation of the current experiments is that they establish clear trends and bottlenecks, not final universal conclusions.

Overall, the experiments validate the project at three levels. Multimodal evidence is necessary, query routing is beneficial, and graph expansion is functionally integrated but not yet strong enough to produce top-line gains. This constitutes a coherent and honest experimental closure for the current version of the system.

# References

[1] Faysse, M., et al. (2024). *ColPali*. arXiv:2407.01449.  
[2] Yu, et al. (2024). *VisRAG*. arXiv:2410.10594.  
[3] Chen, et al. (2024). *BGE M3-Embedding*. arXiv:2309.07597.  
[4] Mathew, et al. (2021). *DocVQA*. WACV 2021.  
[5] Ma, et al. (2024). *MMLongBench-Doc*. arXiv:2407.07930.  
[6] Tanaka, et al. (2023). *SlideVQA*. AAAI 2023.  
[7] Lewis, et al. (2020). *Retrieval-Augmented Generation*. NeurIPS 2020.  
[8] Radford, et al. (2021). *CLIP*. ICML 2021.  
[9] Chroma Research Team. (2023). *ChromaDB*. GitHub.  
[10] Hagberg, A., et al. (2008). *NetworkX*. SciPy 2008.  
