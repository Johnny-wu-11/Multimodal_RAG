# EDA Report

## 1. Overview

This exploratory data analysis focuses on two layers of the current project:

- the **evaluation data itself**, including question-type balance, gold-evidence structure, and paper coverage;
- the **latest system outcomes**, including routed retrieval behavior and end-to-end answer quality.

The goal of this EDA is not only to visualize the dataset, but also to explain why the current multimodal RAG system behaves the way it does.

## 2. Question Type Distribution

![Question type distribution](question_type_distribution.png)

The evaluation set is nearly balanced across the four target routes: **8 fact questions**, **8 visual questions**, **7 table questions**, and **7 cross-page questions**. This is useful because it makes the routing analysis more meaningful: the system is not being evaluated on a heavily skewed question mix.

## 3. Gold Evidence Modality Mix

![Gold evidence modality mix](gold_evidence_modality_mix.png)

This figure validates the route design directly from the annotation set.

- **Fact** questions depend almost entirely on text evidence.
- **Visual** questions depend almost entirely on image evidence.
- **Table** questions depend almost entirely on table evidence.
- **Cross-page** questions are mixed, drawing from text, image, and table evidence together.

This is one of the strongest arguments for route-aware retrieval in the project: the gold evidence pattern itself is modality-specific.

## 4. Question Coverage Across Papers

![Questions per paper](questions_per_paper.png)

The evaluation questions are spread across multiple papers rather than being concentrated in a single document. The most represented papers include `clip_paper`, `11_MetaGPT_Agent_Framework`, `29_Latent_Diffusion_Models`, `31_Protein_Structure_AlphaFold`, and `34_Deep_Learning_Antibiotics`.

This matters because it reduces the risk that the system is only solving a narrow document-specific pattern.

## 5. Evidence Graph Structure

![Graph structure distribution](graph_structure_distribution.png)

The graph contains a large number of **text nodes**, fewer **image nodes**, and fewer still **table nodes**. On the edge side, **same-section** links dominate, while **caption-binding** and **cross-reference** edges are much sparser.

This explains an important project observation: the graph is easy to activate, because section-level proximity is common, but it is harder for the graph to produce large gains, because stronger long-range edges are relatively limited.

## 6. RQ2 Retrieval by Question Type

![RQ2 retrieval by type](rq2_recall_by_type.png)

This figure shows the clearest positive experimental result in the current system.

- **Visual** retrieval improves substantially with routing.
- **Cross-page** retrieval improves moderately.
- **Table** retrieval remains strong but does not change much.
- **Fact** retrieval improves from zero to **25% Recall@10**, but it still lags far behind the other routes.

So the EDA supports a careful conclusion: routing works, but the factual text branch remains the main bottleneck.

## 7. Fact Case Breakdown

![Fact case breakdown](fact_case_breakdown.png)

This chart makes the factual bottleneck more concrete. Under the upgraded routed setting, only **2 out of 8** fact questions are successfully recalled at top-10, while the remaining **6** still miss the gold evidence.

This pattern is consistent with the retrieval diagnosis we already observed:

- the route is now correct;
- the problem is no longer route selection;
- the remaining difficulty lies in fine-grained factual text retrieval and evidence alignment.

## 8. End-to-End Answer Quality

![E2E score by type](e2e_score_by_type.png)

The end-to-end answer scores are highest for **table questions** and weakest for **cross-page questions**. Fact questions improve compared with the earlier system state, but they still remain far below the stronger retrieval routes.

This matters because it confirms a key project claim: answer quality is following retrieval quality. In other words, the current system is still limited more by evidence retrieval than by answer generation.

## 9. Key Takeaways

The EDA suggests five main conclusions:

1. The dataset is small but structurally diverse.
2. The route design is justified by the gold evidence pattern.
3. Cross-page questions are the only truly mixed-modality category.
4. The graph is structurally rich but dominated by local edges.
5. The main unresolved bottlenecks are factual text retrieval and cross-page evidence composition.
