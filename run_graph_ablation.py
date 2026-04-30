import argparse
import csv
import io
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import chromadb
import torch
from sentence_transformers import SentenceTransformer

from model_loader import build_jina_clip_sentence_transformer
from graph_retriever import EvidenceGraphRetriever, get_keyword_bonus, vector_rrf_search
from query_router import RELAXED_ROUTING_TABLE


warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


def compute_recall_at_k(retrieved_ids, ground_truth_ids, k):
    gt_set = set(ground_truth_ids)
    if not gt_set:
        return 0.0
    hits = sum(1 for doc_id in retrieved_ids[:k] if doc_id in gt_set)
    return hits / len(gt_set)


def compute_hit_at_k(retrieved_ids, ground_truth_ids, k):
    gt_set = set(ground_truth_ids)
    return float(any(doc_id in gt_set for doc_id in retrieved_ids[:k]))


def compute_mrr(retrieved_ids, ground_truth_ids, k):
    gt_set = set(ground_truth_ids)
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in gt_set:
            return 1.0 / rank
    return 0.0


def summarize_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["experiment"], row["config_name"])].append(row)

    summary = defaultdict(dict)
    for (experiment, config_name), items in grouped.items():
        count = len(items)
        summary[experiment][config_name] = {
            "count": count,
            "recall_at_10": sum(item["recall_at_10"] for item in items) / count,
            "hit_at_10": sum(item["hit_at_10"] for item in items) / count,
            "mrr_at_10": sum(item["mrr_at_10"] for item in items) / count,
            "graph_used_rate": sum(item["graph_used"] for item in items) / count,
            "avg_graph_candidates": sum(item["graph_candidate_count"] for item in items) / count,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run the minimal RQ3 graph ablations.")
    parser.add_argument("--annotation-file", default="annotation_set_v2.json")
    parser.add_argument("--graph-path", default="results/minimal_closure/rq3/evidence_graph.pkl")
    parser.add_argument("--graph-index", default="results/minimal_closure/rq3/evidence_graph_index.json")
    parser.add_argument("--output-dir", default="results/minimal_closure/rq3")
    parser.add_argument("--eval-k", type=int, default=10)
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = json.loads(Path(args.annotation_file).read_text(encoding="utf-8"))["dataset"]
    cp_dataset = [item for item in dataset if item["expected_route"] == "cross-page"]

    client = chromadb.PersistentClient(path="./rag_database")
    collections = {
        "text": client.get_collection(name="text_db"),
        "image": client.get_collection(name="image_db"),
        "table": client.get_collection(name="table_db"),
    }

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = build_jina_clip_sentence_transformer(SentenceTransformer, torch, device=device)
    retriever = EvidenceGraphRetriever(
        graph_path=args.graph_path,
        index_path=args.graph_index,
    )
    if not retriever.available:
        raise FileNotFoundError("Graph assets are not available for RQ3 ablations.")

    route_config = RELAXED_ROUTING_TABLE["cross-page"]
    hop_configs = (
        ("vector_only", 0, None),
        ("hop_1_all_edges", 1, None),
        ("hop_2_all_edges", 2, None),
    )
    edge_configs = (
        ("all_edges", None),
        ("caption_only", {"caption_binding"}),
        ("same_section_only", {"same_section"}),
        ("cross_ref_only", {"cross_ref"}),
    )

    rows = []

    for item in cp_dataset:
        question = item["question"]
        gt_ids = item["relevant_chunks"]
        qid = item["id"]

        with torch.no_grad():
            q_vec = model.encode(question).tolist()

        vector_bundle = vector_rrf_search(
            query=question,
            q_vec=q_vec,
            route_config=route_config,
            collections=collections,
            query_route="cross-page",
            fetch_k=None,
            keyword_bonus_fn=get_keyword_bonus,
        )

        for config_name, hops, allowed_edge_types in hop_configs:
            if hops == 0:
                top_ids = vector_bundle["sorted_ids"][: args.eval_k]
                graph_used = False
                graph_candidate_count = 0
            else:
                bundle = retriever.retrieve(
                    query=question,
                    q_type="cross-page",
                    q_vec=q_vec,
                    collections=collections,
                    route_config=route_config,
                    top_k=args.eval_k,
                    vector_bundle=vector_bundle,
                    keyword_bonus_fn=get_keyword_bonus,
                    expansion_hops=hops,
                    allowed_edge_types=allowed_edge_types,
                )
                top_ids = bundle["top_ids"]
                graph_used = bool(bundle["graph_used"])
                graph_candidate_count = len(bundle["graph_scores"])

            rows.append(
                {
                    "experiment": "hop_ablation",
                    "config_name": config_name,
                    "question_id": qid,
                    "recall_at_10": compute_recall_at_k(top_ids, gt_ids, args.eval_k),
                    "hit_at_10": compute_hit_at_k(top_ids, gt_ids, args.eval_k),
                    "mrr_at_10": compute_mrr(top_ids, gt_ids, args.eval_k),
                    "graph_used": int(graph_used),
                    "graph_candidate_count": graph_candidate_count,
                }
            )

        for config_name, allowed_edge_types in edge_configs:
            bundle = retriever.retrieve(
                query=question,
                q_type="cross-page",
                q_vec=q_vec,
                collections=collections,
                route_config=route_config,
                top_k=args.eval_k,
                vector_bundle=vector_bundle,
                keyword_bonus_fn=get_keyword_bonus,
                expansion_hops=1,
                allowed_edge_types=allowed_edge_types,
            )
            top_ids = bundle["top_ids"]
            rows.append(
                {
                    "experiment": "edge_ablation",
                    "config_name": config_name,
                    "question_id": qid,
                    "recall_at_10": compute_recall_at_k(top_ids, gt_ids, args.eval_k),
                    "hit_at_10": compute_hit_at_k(top_ids, gt_ids, args.eval_k),
                    "mrr_at_10": compute_mrr(top_ids, gt_ids, args.eval_k),
                    "graph_used": int(bundle["graph_used"]),
                    "graph_candidate_count": len(bundle["graph_scores"]),
                }
            )

    detail_path = output_dir / "rq3_detail.csv"
    with detail_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "experiment",
                "config_name",
                "question_id",
                "recall_at_10",
                "hit_at_10",
                "mrr_at_10",
                "graph_used",
                "graph_candidate_count",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_rows(rows)
    summary_path = output_dir / "rq3_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    for experiment, configs in summary.items():
        print(f"[{experiment}]")
        for config_name, metrics in configs.items():
            print(
                f"  {config_name}: "
                f"Recall@10={metrics['recall_at_10']:.2%}, "
                f"Hit@10={metrics['hit_at_10']:.2%}, "
                f"MRR@10={metrics['mrr_at_10']:.4f}, "
                f"GraphUsed={metrics['graph_used_rate']:.2%}"
            )

    print(f"Wrote RQ3 detail to: {detail_path}")
    print(f"Wrote RQ3 summary to: {summary_path}")


if __name__ == "__main__":
    main()
