import argparse
import csv
import io
import json
import sys
import warnings
from pathlib import Path

from model_loader import build_jina_clip_sentence_transformer
from graph_retriever import EvidenceGraphRetriever, get_keyword_bonus, vector_rrf_search
from query_router import RELAXED_ROUTING_TABLE, route_query
from text_hybrid_support import FixedTextAligner, build_eval_target_map, compute_metrics

try:
    import chromadb
except ImportError:
    chromadb = None

try:
    import torch
except ImportError:
    torch = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
def main():
    parser = argparse.ArgumentParser(description="Run Router EDA with optional graph expansion.")
    parser.add_argument("--annotation-file", default="annotation_set.json")
    parser.add_argument("--output-file", default="router_eda_data.csv")
    parser.add_argument("--graph-path", default="evidence_graph.pkl")
    parser.add_argument("--graph-index", default="evidence_graph_index.json")
    parser.add_argument("--fixed-collection", default="text_db_fixed512")
    args = parser.parse_args()

    missing = []
    if chromadb is None:
        missing.append("chromadb")
    if torch is None:
        missing.append("torch")
    if SentenceTransformer is None:
        missing.append("sentence_transformers")
    if missing:
        print(f"Missing dependencies: {', '.join(missing)}")
        return

    print("Starting Router EDA: Baseline vs Router vs Router+Graph (Recall@10)")

    with open(args.annotation_file, "r", encoding="utf-8") as f:
        dataset = json.load(f)["dataset"]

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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = build_jina_clip_sentence_transformer(SentenceTransformer, torch, device=device)
    eval_target_map = build_eval_target_map(dataset, collections.get("_text_aligner"))

    graph_retriever = EvidenceGraphRetriever(
        graph_path=args.graph_path,
        index_path=args.graph_index,
    )
    if graph_retriever.available:
        print("Graph assets detected. Cross-page questions will use 1-hop expansion.")
    else:
        print("Graph assets not found. Router+Graph will fall back to vector-only retrieval.")

    fetch_k = 150
    eval_k = 10

    eda_data = []
    total_base_recall = 0.0
    total_route_recall = 0.0
    total_graph_recall = 0.0
    total_base_hit = 0.0
    total_route_hit = 0.0
    total_graph_hit = 0.0
    fallback_count = 0
    cross_page_count = 0
    cross_page_graph_used = 0

    for item in dataset:
        query = item["question"]
        gt_ids = item["relevant_chunks"]
        q_id = item["id"]
        eval_target = eval_target_map.get(
            q_id,
            {"gt_ids": gt_ids, "alias_to_gt": {gt_id: gt_id for gt_id in gt_ids}},
        )
        true_type = q_id.split("_")[0]

        print(f"\nEvaluating [{q_id}]: {query[:60]}...")

        with torch.no_grad():
            q_vec = model.encode(query).tolist()

        base_bundle = vector_rrf_search(
            query=query,
            q_vec=q_vec,
            route_config={"text": fetch_k, "text_fixed": fetch_k, "table": fetch_k, "image": fetch_k},
            collections=collections,
            query_route="fixed-fusion",
            fetch_k=None,
            keyword_bonus_fn=None,
        )
        base_top_ids = base_bundle["sorted_ids"][:eval_k]
        base_recall, base_mrr, base_hit = compute_metrics(base_top_ids, eval_target, k=eval_k)

        routing_decision = route_query(query)
        route_type = routing_decision["route"]
        route_config = RELAXED_ROUTING_TABLE[route_type]

        route_bundle = vector_rrf_search(
            query=query,
            q_vec=q_vec,
            route_config=route_config,
            collections=collections,
            query_route=route_type,
            fetch_k=None,
            keyword_bonus_fn=get_keyword_bonus,
        )
        route_top_ids = route_bundle["sorted_ids"][:eval_k]
        route_recall, route_mrr, route_hit = compute_metrics(route_top_ids, eval_target, k=eval_k)

        graph_bundle = graph_retriever.retrieve(
            query=query,
            q_type=route_type,
            q_vec=q_vec,
            collections=collections,
            route_config=route_config,
            top_k=eval_k,
            vector_bundle=route_bundle,
            keyword_bonus_fn=get_keyword_bonus,
        )
        graph_top_ids = graph_bundle["top_ids"]
        graph_recall, graph_mrr, graph_hit = compute_metrics(graph_top_ids, eval_target, k=eval_k)

        print(
            f"  -> Baseline: {base_recall:.2f} | "
            f"Router: {route_recall:.2f} | "
            f"Router+Graph: {graph_recall:.2f} | "
            f"Fallback: {routing_decision['used_fallback']}"
        )

        total_base_recall += base_recall
        total_route_recall += route_recall
        total_graph_recall += graph_recall
        total_base_hit += base_hit
        total_route_hit += route_hit
        total_graph_hit += graph_hit
        fallback_count += int(routing_decision["used_fallback"])

        if route_type == "cross-page":
            cross_page_count += 1
            cross_page_graph_used += int(graph_bundle["graph_used"])

        eda_data.append(
            {
                "Question_ID": q_id,
                "Question_Type_GT": true_type,
                "Detected_Intent": route_type,
                "Routing_Source": routing_decision["source"],
                "Fallback_Triggered": int(routing_decision["used_fallback"]),
                "Routing_Confidence": round(routing_decision["confidence"], 4),
                "Baseline_Recall": round(base_recall, 4),
                "Baseline_Hit": int(base_hit),
                "Baseline_MRR": round(base_mrr, 4),
                "Routed_Recall": round(route_recall, 4),
                "Routed_Hit": int(route_hit),
                "Routed_MRR": round(route_mrr, 4),
                "Graph_Recall": round(graph_recall, 4),
                "Graph_Hit": int(graph_hit),
                "Graph_MRR": round(graph_mrr, 4),
                "Graph_Available": int(graph_bundle["graph_available"]),
                "Graph_Used": int(graph_bundle["graph_used"]),
                "Graph_Candidate_Count": len(graph_bundle["graph_scores"]),
                "Recall_Diff": round(route_recall - base_recall, 4),
                "Graph_Recall_Diff": round(graph_recall - route_recall, 4),
            }
        )

    csv_file = Path(args.output_file)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    with csv_file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Question_ID",
                "Question_Type_GT",
                "Detected_Intent",
                "Routing_Source",
                "Fallback_Triggered",
                "Routing_Confidence",
                "Baseline_Recall",
                "Baseline_Hit",
                "Baseline_MRR",
                "Routed_Recall",
                "Routed_Hit",
                "Routed_MRR",
                "Graph_Recall",
                "Graph_Hit",
                "Graph_MRR",
                "Graph_Available",
                "Graph_Used",
                "Graph_Candidate_Count",
                "Recall_Diff",
                "Graph_Recall_Diff",
            ],
        )
        writer.writeheader()
        writer.writerows(eda_data)

    total_count = max(len(dataset), 1)
    print("\nRouting evaluation summary")
    print("-" * 52)
    print(f"Baseline average Recall@10 : {total_base_recall / total_count:.2%}")
    print(f"Router average Recall@10   : {total_route_recall / total_count:.2%}")
    print(f"Graph average Recall@10    : {total_graph_recall / total_count:.2%}")
    print(f"Baseline average Hit@10    : {total_base_hit / total_count:.2%}")
    print(f"Router average Hit@10      : {total_route_hit / total_count:.2%}")
    print(f"Graph average Hit@10       : {total_graph_hit / total_count:.2%}")
    print(f"Fallback trigger rate      : {fallback_count / total_count:.2%}")
    if cross_page_count:
        print(f"Cross-page share           : {cross_page_count / total_count:.2%}")
        print(f"Cross-page graph usage     : {cross_page_graph_used / cross_page_count:.2%}")
    print("-" * 52)

    print(f"\nEDA completed. Top-10 details written to: {csv_file}")


if __name__ == "__main__":
    main()
