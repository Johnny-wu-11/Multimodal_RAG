import argparse
import csv
import io
import json
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import chromadb
import torch
from sentence_transformers import SentenceTransformer

from model_loader import build_jina_clip_sentence_transformer
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
TOKEN_RE = re.compile(r"[a-z0-9]+")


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
    summary = {}
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["system"], row["question_type"])].append(row)
        grouped[(row["system"], "__overall__")].append(row)

    for (system, question_type), items in grouped.items():
        count = len(items)
        summary.setdefault(system, {})
        summary[system][question_type] = {
            "count": count,
            "recall_at_5": sum(item["recall_at_5"] for item in items) / count,
            "recall_at_10": sum(item["recall_at_10"] for item in items) / count,
            "hit_at_10": sum(item["hit_at_10"] for item in items) / count,
            "mrr_at_10": sum(item["mrr_at_10"] for item in items) / count,
        }
    return summary


def normalize_text(text):
    return " ".join((text or "").lower().split())


def tokenize(text):
    return set(TOKEN_RE.findall((text or "").lower()))


def build_where_clause(allowed_papers):
    if not allowed_papers:
        return None
    return {"source_paper": {"$in": sorted(allowed_papers)}}


def query_collection_ids(collection, q_vec, n_results, where=None):
    if collection is None or n_results <= 0:
        return []

    try:
        result = collection.query(
            query_embeddings=[q_vec],
            n_results=n_results,
            where=where,
        )
        return result.get("ids", [[]])[0]
    except Exception:
        return []


def vector_rrf_filtered_search(q_vec, route_config, collections, fetch_k=None, rrf_k=60, where=None):
    raw_results = {}
    rrf_scores = defaultdict(float)

    for modality in ("text", "table", "image"):
        n_results = fetch_k if fetch_k is not None else route_config.get(modality, 0)
        if n_results <= 0:
            continue

        ids = query_collection_ids(collections.get(modality), q_vec, n_results, where=where)
        raw_results[modality] = ids
        for rank, doc_id in enumerate(ids):
            rrf_scores[doc_id] += 1.0 / (rrf_k + rank + 1)

    sorted_docs = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
    return {
        "raw_results": raw_results,
        "scores": dict(rrf_scores),
        "sorted_docs": sorted_docs,
        "sorted_ids": [doc_id for doc_id, _ in sorted_docs],
    }


def infer_collection_name(doc_id):
    if "_table_" in doc_id:
        return "table"
    if "__page_" in doc_id and (doc_id.endswith(".jpeg") or doc_id.endswith(".jpg") or doc_id.endswith(".png")):
        return "image"
    return "text"


def build_evidence_lookup(collections, dataset):
    wanted_ids = defaultdict(set)
    for item in dataset:
        for doc_id in item["relevant_chunks"]:
            wanted_ids[infer_collection_name(doc_id)].add(doc_id)

    lookup = {}
    for collection_name, ids in wanted_ids.items():
        if not ids:
            continue
        collection = collections[collection_name]
        records = collection.get(ids=sorted(ids), include=["documents", "metadatas"])
        for doc_id, document, metadata in zip(
            records.get("ids", []),
            records.get("documents", []),
            records.get("metadatas", []),
        ):
            metadata = metadata or {}
            if collection_name == "table":
                evidence_text = metadata.get("original_markdown") or document or ""
            else:
                evidence_text = document or ""
            lookup[doc_id] = {
                "source_paper": metadata.get("source_paper"),
                "text": evidence_text,
                "normalized_text": normalize_text(evidence_text),
                "tokens": tokenize(evidence_text),
            }
    return lookup


def build_fixed_chunk_index(fixed_collection, where_clause=None):
    total = fixed_collection.count()
    records = fixed_collection.get(
        include=["documents", "metadatas"],
        limit=total,
        where=where_clause,
    )
    by_paper = defaultdict(list)
    for doc_id, document, metadata in zip(
        records.get("ids", []),
        records.get("documents", []),
        records.get("metadatas", []),
    ):
        metadata = metadata or {}
        source_paper = metadata.get("source_paper")
        by_paper[source_paper].append(
            {
                "id": doc_id,
                "text": document or "",
                "normalized_text": normalize_text(document or ""),
                "tokens": tokenize(document or ""),
            }
        )
    return by_paper


def score_fixed_candidate(evidence, candidate):
    evidence_tokens = evidence["tokens"]
    candidate_tokens = candidate["tokens"]
    if not evidence_tokens or not candidate_tokens:
        return 0.0

    overlap = evidence_tokens & candidate_tokens
    recall = len(overlap) / len(evidence_tokens)
    precision = len(overlap) / len(candidate_tokens)

    evidence_text = evidence["normalized_text"]
    candidate_text = candidate["normalized_text"]
    exactish = 0.0
    if evidence_text and candidate_text:
        if evidence_text in candidate_text:
            exactish = 1.0
        elif len(evidence_text) > 120 and candidate_text in evidence_text:
            exactish = 0.7

    return (5.0 * exactish) + (3.0 * recall) + precision


def map_gt_ids_to_fixed(gt_ids, evidence_lookup, fixed_chunks_by_paper, fallback_papers):
    mapped_ids = []
    for gt_id in gt_ids:
        evidence = evidence_lookup.get(gt_id)
        if not evidence:
            continue

        candidate_papers = []
        if evidence.get("source_paper"):
            candidate_papers.append(evidence["source_paper"])
        candidate_papers.extend(paper for paper in fallback_papers if paper not in candidate_papers)

        scored = []
        for paper in candidate_papers:
            for candidate in fixed_chunks_by_paper.get(paper, []):
                score = score_fixed_candidate(evidence, candidate)
                if score > 0:
                    scored.append((score, candidate["id"]))

        if not scored:
            continue

        scored.sort(reverse=True)
        top_score = scored[0][0]
        for score, doc_id in scored[:3]:
            if score >= max(0.4, top_score * 0.75):
                mapped_ids.append(doc_id)

    return list(dict.fromkeys(mapped_ids))


def main():
    parser = argparse.ArgumentParser(description="Run the minimal RQ1 baseline comparison.")
    parser.add_argument("--annotation-file", default="annotation_set_v2.json")
    parser.add_argument("--fixed-collection", default="text_db_fixed512")
    parser.add_argument("--text-collection", default="text_db")
    parser.add_argument("--image-collection", default="image_db")
    parser.add_argument("--table-collection", default="table_db")
    parser.add_argument("--output-dir", default="results/minimal_closure/rq1")
    parser.add_argument("--fetch-k", type=int, default=150)
    parser.add_argument("--eval-k", type=int, default=10)
    parser.add_argument("--device", default="")
    parser.add_argument("--papers-file", default="")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = json.loads(Path(args.annotation_file).read_text(encoding="utf-8"))["dataset"]
    allowed_papers = set()
    if args.papers_file:
        for line in Path(args.papers_file).read_text(encoding="utf-8").splitlines():
            paper = line.strip()
            if paper:
                allowed_papers.add(paper)
    where_clause = build_where_clause(allowed_papers)

    client = chromadb.PersistentClient(path="./rag_database")
    fixed_collection = client.get_collection(name=args.fixed_collection)
    structured_collections = {
        "text": client.get_collection(name=args.text_collection),
        "image": client.get_collection(name=args.image_collection),
        "table": client.get_collection(name=args.table_collection),
    }
    evidence_lookup = build_evidence_lookup(structured_collections, dataset)
    fixed_chunks_by_paper = build_fixed_chunk_index(fixed_collection, where_clause=where_clause)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = build_jina_clip_sentence_transformer(SentenceTransformer, torch, device=device)

    rows = []
    structured_route = {"text": args.fetch_k, "image": args.fetch_k, "table": args.fetch_k}

    for item in dataset:
        question = item["question"]
        gt_ids = item["relevant_chunks"]
        fixed_gt_ids = map_gt_ids_to_fixed(
            gt_ids,
            evidence_lookup=evidence_lookup,
            fixed_chunks_by_paper=fixed_chunks_by_paper,
            fallback_papers=item.get("source_papers", []),
        )
        qid = item["id"]
        question_type = item["type"]

        with torch.no_grad():
            q_vec = model.encode(question).tolist()

        fixed_result = fixed_collection.query(
            query_embeddings=[q_vec],
            n_results=args.fetch_k,
            where=where_clause,
        )
        fixed_ids = fixed_result.get("ids", [[]])[0]

        structured_bundle = vector_rrf_filtered_search(
            q_vec=q_vec,
            route_config=structured_route,
            collections=structured_collections,
            fetch_k=None,
            where=where_clause,
        )
        structured_ids = structured_bundle["sorted_ids"]

        for system_name, retrieved_ids in (
            ("text_fixed512", fixed_ids),
            ("structured_multimodal", structured_ids),
        ):
            eval_gt_ids = fixed_gt_ids if system_name == "text_fixed512" else gt_ids
            rows.append(
                {
                    "system": system_name,
                    "question_id": qid,
                    "question_type": question_type,
                    "recall_at_5": compute_recall_at_k(retrieved_ids, eval_gt_ids, 5),
                    "recall_at_10": compute_recall_at_k(retrieved_ids, eval_gt_ids, args.eval_k),
                    "hit_at_10": compute_hit_at_k(retrieved_ids, eval_gt_ids, args.eval_k),
                    "mrr_at_10": compute_mrr(retrieved_ids, eval_gt_ids, args.eval_k),
                }
            )

    detail_path = output_dir / "rq1_detail.csv"
    with detail_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["system", "question_id", "question_type", "recall_at_5", "recall_at_10", "hit_at_10", "mrr_at_10"],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_rows(rows)
    summary_path = output_dir / "rq1_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    for system, metrics_by_type in summary.items():
        overall = metrics_by_type["__overall__"]
        print(
            f"{system}: "
            f"Recall@5={overall['recall_at_5']:.2%}, "
            f"Recall@10={overall['recall_at_10']:.2%}, "
            f"Hit@10={overall['hit_at_10']:.2%}, "
            f"MRR@10={overall['mrr_at_10']:.4f}"
        )

    print(f"Wrote RQ1 detail to: {detail_path}")
    print(f"Wrote RQ1 summary to: {summary_path}")


if __name__ == "__main__":
    main()
