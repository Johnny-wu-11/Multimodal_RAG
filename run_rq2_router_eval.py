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
from graph_retriever import get_keyword_bonus, vector_rrf_search
from query_router import RELAXED_ROUTING_TABLE, route_query, rule_classify
from text_hybrid_support import (
    FixedTextAligner,
    build_eval_target_map,
    compute_hit_at_k,
    compute_mrr_at_k,
    compute_recall_at_k,
)


warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


def get_strategy_decision(question, strategy_name):
    if strategy_name == "fixed_fusion":
        return {
            "route": "fixed-fusion",
            "confidence": 1.0,
            "source": "fixed",
            "used_fallback": False,
        }

    if strategy_name == "rule_only":
        route, confidence = rule_classify(question)
        return {
            "route": route,
            "confidence": confidence,
            "source": "rule_only",
            "used_fallback": False,
        }

    if strategy_name == "router_fallback":
        return route_query(question)

    raise ValueError(f"Unsupported strategy: {strategy_name}")


def summarize_rows(rows):
    summary = {}
    grouped = defaultdict(list)

    for row in rows:
        grouped[(row["strategy"], "__overall__")].append(row)
        grouped[(row["strategy"], row["question_type"])].append(row)

    for (strategy, question_type), items in grouped.items():
        count = len(items)
        summary.setdefault(strategy, {})
        summary[strategy][question_type] = {
            "count": count,
            "recall_at_10": sum(item["recall_at_10"] for item in items) / count,
            "hit_at_10": sum(item["hit_at_10"] for item in items) / count,
            "mrr_at_10": sum(item["mrr_at_10"] for item in items) / count,
            "fallback_rate": sum(item["used_fallback"] for item in items) / count,
        }
        routed_items = [item for item in items if item["predicted_route"]]
        if routed_items:
            summary[strategy][question_type]["route_accuracy"] = (
                sum(item["route_correct"] for item in routed_items) / len(routed_items)
            )
            misrouted = [item for item in routed_items if not item["route_correct"]]
            if misrouted:
                summary[strategy][question_type]["misroute_delta_vs_fixed"] = (
                    sum(item["delta_vs_fixed"] for item in misrouted) / len(misrouted)
                )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run the minimal RQ2 router evaluation.")
    parser.add_argument("--annotation-file", default="annotation_set_v2.json")
    parser.add_argument("--output-dir", default="results/minimal_closure/rq2")
    parser.add_argument("--fixed-collection", default="text_db_fixed512")
    parser.add_argument("--fetch-k", type=int, default=150)
    parser.add_argument("--eval-k", type=int, default=10)
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = json.loads(Path(args.annotation_file).read_text(encoding="utf-8"))["dataset"]
    client = chromadb.PersistentClient(path="./rag_database")
    collections = {
        "text": client.get_collection(name="text_db"),
        "image": client.get_collection(name="image_db"),
        "table": client.get_collection(name="table_db"),
    }
    try:
        fixed_collection = client.get_collection(name=args.fixed_collection)
    except Exception:
        fixed_collection = None

    if fixed_collection is not None:
        collections["text_fixed"] = fixed_collection
        collections["_text_aligner"] = FixedTextAligner(
            fixed_collection=fixed_collection,
            structured_collection=collections["text"],
        )
        aligner = collections["_text_aligner"]
        print(
            "Hybrid text bridge: "
            f"{aligner.stats['mapped_fixed_docs']}/{aligner.stats['fixed_docs']} fixed chunks mapped"
        )
    else:
        print("Hybrid text bridge: fixed text collection not found, using structured text only")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = build_jina_clip_sentence_transformer(SentenceTransformer, torch, device=device)
    eval_target_map = build_eval_target_map(dataset, collections.get("_text_aligner"))

    strategies = ("fixed_fusion", "rule_only", "router_fallback")
    rows = []

    for item in dataset:
        qid = item["id"]
        question = item["question"]
        gt_ids = item["relevant_chunks"]
        eval_target = eval_target_map.get(qid, {"gt_ids": gt_ids, "alias_to_gt": {gt_id: gt_id for gt_id in gt_ids}})
        question_type = item["type"]
        expected_route = item["expected_route"]

        with torch.no_grad():
            q_vec = model.encode(question).tolist()

        fixed_bundle = vector_rrf_search(
            query=question,
            q_vec=q_vec,
            route_config=RELAXED_ROUTING_TABLE["fixed-fusion"],
            collections=collections,
            query_route="fixed-fusion",
            fetch_k=None,
            keyword_bonus_fn=None,
        )
        fixed_ids = fixed_bundle["sorted_ids"]
        fixed_recall = compute_recall_at_k(fixed_ids, eval_target, args.eval_k)

        for strategy in strategies:
            decision = get_strategy_decision(question, strategy)
            route = decision["route"]
            route_config = RELAXED_ROUTING_TABLE[route]
            bundle = vector_rrf_search(
                query=question,
                q_vec=q_vec,
                route_config=route_config,
                collections=collections,
                query_route=route,
                fetch_k=None,
                keyword_bonus_fn=get_keyword_bonus,
            )
            top_ids = bundle["sorted_ids"]
            recall_at_10 = compute_recall_at_k(top_ids, eval_target, args.eval_k)

            rows.append(
                {
                    "strategy": strategy,
                    "question_id": qid,
                    "question_type": question_type,
                    "expected_route": expected_route,
                    "predicted_route": "" if strategy == "fixed_fusion" else route,
                    "route_correct": int(route == expected_route) if strategy != "fixed_fusion" else "",
                    "used_fallback": int(decision.get("used_fallback", False)),
                    "routing_source": decision["source"],
                    "routing_confidence": round(float(decision.get("confidence", 0.0)), 4),
                    "recall_at_10": recall_at_10,
                    "hit_at_10": compute_hit_at_k(top_ids, eval_target, args.eval_k),
                    "mrr_at_10": compute_mrr_at_k(top_ids, eval_target, args.eval_k),
                    "delta_vs_fixed": recall_at_10 - fixed_recall,
                }
            )

    detail_path = output_dir / "rq2_detail.csv"
    with detail_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "strategy",
                "question_id",
                "question_type",
                "expected_route",
                "predicted_route",
                "route_correct",
                "used_fallback",
                "routing_source",
                "routing_confidence",
                "recall_at_10",
                "hit_at_10",
                "mrr_at_10",
                "delta_vs_fixed",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_rows(rows)
    summary_path = output_dir / "rq2_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    for strategy, metrics_by_type in summary.items():
        overall = metrics_by_type["__overall__"]
        route_msg = ""
        if "route_accuracy" in overall:
            route_msg = f", RouteAcc={overall['route_accuracy']:.2%}"
        print(
            f"{strategy}: Recall@10={overall['recall_at_10']:.2%}, "
            f"Hit@10={overall['hit_at_10']:.2%}, "
            f"MRR@10={overall['mrr_at_10']:.4f}, "
            f"Fallback={overall['fallback_rate']:.2%}{route_msg}"
        )

    print(f"Wrote RQ2 detail to: {detail_path}")
    print(f"Wrote RQ2 summary to: {summary_path}")


if __name__ == "__main__":
    main()
