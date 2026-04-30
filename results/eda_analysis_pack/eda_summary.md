# EDA Summary

## 1. Dataset Shape

- Total questions: 30
- Fact / Visual / Table / Cross-page: 8 / 8 / 7 / 7
- The evaluation set is nearly balanced, which makes per-type comparison meaningful.

## 2. Gold Evidence Pattern

- Fact questions rely almost entirely on text evidence.
- Visual questions are dominated by image evidence.
- Table questions are dominated by table evidence.
- Cross-page questions are the only category with clearly mixed evidence modalities.

Modality counts by type:

|            |   Text |   Image |   Table |
|:-----------|-------:|--------:|--------:|
| Fact       |      8 |       0 |       0 |
| Visual     |      0 |       8 |       0 |
| Table      |      0 |       0 |       7 |
| Cross-page |      6 |       4 |       4 |

## 3. Source Paper Coverage

Top papers by number of linked evaluation questions:

- clip_paper: 4
- 11_MetaGPT_Agent_Framework: 3
- 29_Latent_Diffusion_Models: 3
- 31_Protein_Structure_AlphaFold: 3
- 34_Deep_Learning_Antibiotics: 3


## 4. Evidence Graph Structure

- Node composition: {'image_db': 243, 'table_db': 108, 'text_db': 4361}
- Edge composition: {'caption_binding': 300, 'cross_ref': 416, 'same_section': 2160}
- Same-section edges dominate the graph, while caption and cross-reference edges are much sparser.

## 5. End-to-End Observation

- Average E2E scores by type:
- Fact: 2.50
- Visual: 2.75
- Table: 3.86
- Cross-page: 1.57


## 6. Main EDA Takeaways

- The dataset is small but structurally diverse: it contains separate factual, visual, table, and cross-page retrieval demands.
- The gold evidence distribution validates the route design, because each question family is associated with a distinct evidence modality pattern.
- Cross-page questions are the only truly mixed-modality group, which explains why graph support is relevant there.
- The evidence graph is large enough to be functional, but its edge distribution suggests that structural proximity is much more common than explicit cross-reference linkage.
- The final system still struggles most on fact and cross-page questions, which is consistent with the retrieval-side bottlenecks observed earlier.
