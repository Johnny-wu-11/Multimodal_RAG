import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(r"F:\Multimodal-RAG-Project")
RESULT_DIR = ROOT / "results" / "eda_analysis_pack"

ANNOTATION_PATH = ROOT / "annotation_set.json"
GRAPH_INDEX_PATH = ROOT / "results" / "minimal_closure" / "rq3" / "evidence_graph_index.json"
RQ2_SUMMARY_PATH = ROOT / "results" / "system_upgrade" / "rq2_direct_fixed" / "rq2_summary.json"
RQ2_DETAIL_PATH = ROOT / "results" / "system_upgrade" / "rq2_direct_fixed" / "rq2_detail.csv"
E2E_REPORT_PATH = ROOT / "results" / "system_upgrade" / "e2e_direct_fixed" / "e2e_evaluation_report.csv"


QUESTION_TYPE_LABELS = {
    "FACT": "Fact",
    "VISUAL": "Visual",
    "TABLE": "Table",
    "CP": "Cross-page",
}

ROUTE_TYPE_LABELS = {
    "fact": "Fact",
    "visual": "Visual",
    "table": "Table",
    "cross_page": "Cross-page",
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def infer_question_type(question_id: str) -> str:
    prefix = question_id.split("_", 1)[0]
    return QUESTION_TYPE_LABELS.get(prefix, prefix)


def infer_modality(chunk_id: str) -> str:
    lowered = chunk_id.lower()
    if "_table_" in lowered:
        return "Table"
    if ".jpeg" in lowered or ".jpg" in lowered or ".png" in lowered or "__page_" in lowered:
        return "Image"
    return "Text"


def infer_source_paper(chunk_id: str) -> str:
    if "__page_" in chunk_id:
        return chunk_id.split("__page_", 1)[0]
    if "_table_" in chunk_id:
        return chunk_id.split("_table_", 1)[0]
    if "_chunk_" in chunk_id:
        return chunk_id.split("_chunk_", 1)[0]
    return chunk_id


def save_current_figure(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()


def set_plot_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["axes.titlesize"] = 14


def load_annotation_dataset():
    with ANNOTATION_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data["dataset"]


def load_graph_index():
    with GRAPH_INDEX_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_rq2_summary():
    with RQ2_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_question_type_distribution(dataset, out_dir: Path):
    counts = Counter(infer_question_type(item["id"]) for item in dataset)
    order = ["Fact", "Visual", "Table", "Cross-page"]
    values = [counts.get(key, 0) for key in order]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(order, values, color=["#D46A6A", "#3C8DAD", "#7FB069", "#9B59B6"])
    plt.title("Question Type Distribution in the 30-Question Evaluation Set")
    plt.ylabel("Number of Questions")
    plt.ylim(0, max(values) + 2)
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.1, str(value), ha="center", va="bottom")
    save_current_figure(out_dir / "question_type_distribution.png")
    return counts


def plot_gold_evidence_modality_mix(dataset, out_dir: Path):
    type_modality_counter = defaultdict(Counter)
    type_order = ["Fact", "Visual", "Table", "Cross-page"]
    modality_order = ["Text", "Image", "Table"]

    for item in dataset:
        qtype = infer_question_type(item["id"])
        for chunk_id in item["relevant_chunks"]:
            type_modality_counter[qtype][infer_modality(chunk_id)] += 1

    df = pd.DataFrame(
        {
            modality: [type_modality_counter[qtype].get(modality, 0) for qtype in type_order]
            for modality in modality_order
        },
        index=type_order,
    )

    plt.figure(figsize=(9, 5.5))
    bottom = [0] * len(type_order)
    colors = {"Text": "#4C78A8", "Image": "#F58518", "Table": "#54A24B"}
    for modality in modality_order:
        values = df[modality].tolist()
        plt.bar(type_order, values, bottom=bottom, label=modality, color=colors[modality])
        bottom = [b + v for b, v in zip(bottom, values)]
    plt.title("Gold Evidence Modality Mix by Question Type")
    plt.ylabel("Number of Gold Evidence Units")
    plt.legend(frameon=True)
    save_current_figure(out_dir / "gold_evidence_modality_mix.png")
    return df


def plot_questions_per_paper(dataset, out_dir: Path):
    paper_counts = Counter()
    for item in dataset:
        papers = {infer_source_paper(chunk_id) for chunk_id in item["relevant_chunks"]}
        if len(papers) == 1:
            paper_counts[next(iter(papers))] += 1
        else:
            for paper in papers:
                paper_counts[paper] += 1

    top_items = sorted(paper_counts.items(), key=lambda x: (-x[1], x[0]))
    labels = [name for name, _ in top_items]
    values = [count for _, count in top_items]

    plt.figure(figsize=(11, 7))
    bars = plt.barh(labels, values, color="#5DA5DA")
    plt.gca().invert_yaxis()
    plt.title("Evaluation Questions per Source Paper")
    plt.xlabel("Number of Questions")
    for bar, value in zip(bars, values):
        plt.text(value + 0.03, bar.get_y() + bar.get_height() / 2, str(value), va="center")
    save_current_figure(out_dir / "questions_per_paper.png")
    return paper_counts


def plot_graph_structure(graph_index, out_dir: Path):
    meta = graph_index["_meta"]
    nodes = graph_index["nodes"].values()

    collection_counts = Counter(node.get("collection", "unknown") for node in nodes)
    collection_map = {
        "text_db": "Text nodes",
        "image_db": "Image nodes",
        "table_db": "Table nodes",
    }
    node_labels = [collection_map.get(key, key) for key in collection_counts.keys()]
    node_values = list(collection_counts.values())

    edge_counts = meta["edges_by_type"]
    edge_labels = ["same_section", "caption_binding", "cross_ref"]
    edge_values = [edge_counts.get(label, 0) for label in edge_labels]
    edge_display = ["Same-section", "Caption-binding", "Cross-reference"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))

    axes[0].bar(node_labels, node_values, color=["#4C78A8", "#F58518", "#54A24B"])
    axes[0].set_title("Evidence Graph Node Composition")
    axes[0].set_ylabel("Count")
    for idx, value in enumerate(node_values):
        axes[0].text(idx, value + max(node_values) * 0.01, str(value), ha="center")

    axes[1].bar(edge_display, edge_values, color=["#72B7B2", "#E45756", "#B279A2"])
    axes[1].set_title("Evidence Graph Edge Composition")
    axes[1].set_ylabel("Count")
    for idx, value in enumerate(edge_values):
        axes[1].text(idx, value + max(edge_values) * 0.01, str(value), ha="center")

    save_current_figure(out_dir / "graph_structure_distribution.png")
    return collection_counts, edge_counts


def plot_rq2_per_type_gain(rq2_summary, out_dir: Path):
    fixed = rq2_summary["fixed_fusion"]
    routed = rq2_summary["router_fallback"]
    order = ["fact", "visual", "table", "cross_page"]
    labels = [ROUTE_TYPE_LABELS[key] for key in order]
    fixed_values = [fixed[key]["recall_at_10"] * 100 for key in order]
    routed_values = [routed[key]["recall_at_10"] * 100 for key in order]

    x = range(len(order))
    width = 0.34

    plt.figure(figsize=(9.5, 5.5))
    plt.bar([i - width / 2 for i in x], fixed_values, width=width, color="#A0AEC0", label="Fixed fusion")
    plt.bar([i + width / 2 for i in x], routed_values, width=width, color="#2CB1BC", label="Router + fallback")
    plt.xticks(list(x), labels)
    plt.ylabel("Recall@10 (%)")
    plt.title("RQ2 Retrieval Performance by Question Type")
    plt.legend(frameon=True)
    plt.ylim(0, 100)
    save_current_figure(out_dir / "rq2_recall_by_type.png")


def plot_e2e_scores(e2e_path: Path, out_dir: Path):
    df = pd.read_csv(e2e_path)
    type_map = {
        "fact": "Fact",
        "visual": "Visual",
        "table": "Table",
        "cross_page": "Cross-page",
    }
    grouped = (
        df.groupby("Question_Type")["LLM_Score"]
        .mean()
        .rename(index=type_map)
        .reindex(["Fact", "Visual", "Table", "Cross-page"])
    )
    values = grouped.fillna(0).tolist()

    plt.figure(figsize=(8.5, 5))
    bars = plt.bar(grouped.index.tolist(), values, color=["#D46A6A", "#3C8DAD", "#7FB069", "#9B59B6"])
    plt.title("End-to-End Answer Quality by Question Type")
    plt.ylabel("Average LLM-as-Judge Score")
    plt.ylim(0, 5)
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.06, f"{value:.2f}", ha="center")
    save_current_figure(out_dir / "e2e_score_by_type.png")
    return grouped


def plot_fact_case_breakdown(rq2_detail_path: Path, out_dir: Path):
    df = pd.read_csv(rq2_detail_path)
    fact_df = df[(df["strategy"] == "router_fallback") & (df["question_type"] == "fact")].copy()
    fact_df["short_id"] = fact_df["question_id"]
    fact_df["status"] = fact_df["recall_at_10"].apply(lambda x: "Hit" if x > 0 else "Miss")
    colors = fact_df["status"].map({"Hit": "#54A24B", "Miss": "#E45756"})

    plt.figure(figsize=(9, 4.8))
    bars = plt.bar(fact_df["short_id"], fact_df["recall_at_10"] * 100, color=colors)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.title("Fact Questions under the Upgraded Routed Setting")
    plt.ylabel("Recall@10 (%)")
    plt.ylim(0, 110)
    for bar, value in zip(bars, fact_df["recall_at_10"]):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{value * 100:.0f}", ha="center")
    save_current_figure(out_dir / "fact_case_breakdown.png")
    return fact_df


def write_summary(
    out_dir: Path,
    question_counts: Counter,
    modality_df: pd.DataFrame,
    paper_counts: Counter,
    node_counts: Counter,
    edge_counts: dict,
    e2e_grouped: pd.Series,
) -> None:
    top_papers = sorted(paper_counts.items(), key=lambda x: (-x[1], x[0]))[:5]
    summary = f"""# EDA Summary

## 1. Dataset Shape

- Total questions: {sum(question_counts.values())}
- Fact / Visual / Table / Cross-page: {question_counts.get("Fact", 0)} / {question_counts.get("Visual", 0)} / {question_counts.get("Table", 0)} / {question_counts.get("Cross-page", 0)}
- The evaluation set is nearly balanced, which makes per-type comparison meaningful.

## 2. Gold Evidence Pattern

- Fact questions rely almost entirely on text evidence.
- Visual questions are dominated by image evidence.
- Table questions are dominated by table evidence.
- Cross-page questions are the only category with clearly mixed evidence modalities.

Modality counts by type:

{modality_df.to_markdown()}

## 3. Source Paper Coverage

Top papers by number of linked evaluation questions:

"""
    for paper, count in top_papers:
        summary += f"- {paper}: {count}\n"

    summary += f"""

## 4. Evidence Graph Structure

- Node composition: {dict(node_counts)}
- Edge composition: {dict(edge_counts)}
- Same-section edges dominate the graph, while caption and cross-reference edges are much sparser.

## 5. End-to-End Observation

- Average E2E scores by type:
"""
    for name, value in e2e_grouped.items():
        summary += f"- {name}: {value:.2f}\n"

    summary += """

## 6. Main EDA Takeaways

- The dataset is small but structurally diverse: it contains separate factual, visual, table, and cross-page retrieval demands.
- The gold evidence distribution validates the route design, because each question family is associated with a distinct evidence modality pattern.
- Cross-page questions are the only truly mixed-modality group, which explains why graph support is relevant there.
- The evidence graph is large enough to be functional, but its edge distribution suggests that structural proximity is much more common than explicit cross-reference linkage.
- The final system still struggles most on fact and cross-page questions, which is consistent with the retrieval-side bottlenecks observed earlier.
"""

    (out_dir / "eda_summary.md").write_text(summary, encoding="utf-8")


def main():
    ensure_dir(RESULT_DIR)
    set_plot_style()

    dataset = load_annotation_dataset()
    graph_index = load_graph_index()
    rq2_summary = load_rq2_summary()

    question_counts = plot_question_type_distribution(dataset, RESULT_DIR)
    modality_df = plot_gold_evidence_modality_mix(dataset, RESULT_DIR)
    paper_counts = plot_questions_per_paper(dataset, RESULT_DIR)
    node_counts, edge_counts = plot_graph_structure(graph_index, RESULT_DIR)
    plot_rq2_per_type_gain(rq2_summary, RESULT_DIR)
    e2e_grouped = plot_e2e_scores(E2E_REPORT_PATH, RESULT_DIR)
    plot_fact_case_breakdown(RQ2_DETAIL_PATH, RESULT_DIR)

    write_summary(
        RESULT_DIR,
        question_counts,
        modality_df,
        paper_counts,
        node_counts,
        edge_counts,
        e2e_grouped,
    )

    manifest = {
        "output_dir": str(RESULT_DIR),
        "figures": sorted(path.name for path in RESULT_DIR.glob("*.png")),
        "summary": "eda_summary.md",
    }
    (RESULT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
