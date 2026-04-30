import argparse
import csv
import io
import json
import os
import re
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import chromadb
import torch
from openai import AzureOpenAI
from sentence_transformers import SentenceTransformer

from model_loader import build_jina_clip_sentence_transformer
from graph_retriever import EvidenceGraphRetriever, get_keyword_bonus, vector_rrf_search
from query_router import RELAXED_ROUTING_TABLE, route_query
from text_hybrid_support import FixedTextAligner, infer_collection_name


sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

ENDPOINT = os.getenv(
    "AZURE_OPENAI_ENDPOINT",
    "https://jiaxi-mcsi3q1s-eastus2.cognitiveservices.azure.com/",
)
API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "apikey").strip()
DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.2-chat")
API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")


def build_ai_client():
    if not API_KEY or API_KEY.lower() == "apikey":
        print("No valid Azure OpenAI key detected. Set AZURE_OPENAI_API_KEY before running E2E.")
        sys.exit(1)
    if not API_KEY.isascii():
        print("API key contains non-ASCII characters. Please paste a clean key.")
        sys.exit(1)

    return AzureOpenAI(
        api_version=API_VERSION,
        azure_endpoint=ENDPOINT,
        api_key=API_KEY,
    )


def generate_answer(ai_client, question, context_str):
    prompt = f"""You are an academic multimodal RAG assistant.
Answer the user question using only the retrieved evidence below.

Rules:
1. Do not invent facts beyond the evidence.
2. If the evidence is incomplete, say the evidence is insufficient.
3. Prefer precise values, table details, and figure findings when present.

[Retrieved Evidence]
{context_str}

[Question]
{question}
"""
    try:
        response = ai_client.chat.completions.create(
            model=DEPLOYMENT,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        return f"Error: {exc}"


def llm_judge(ai_client, question, reference_answer, generated_answer):
    prompt = f"""You are grading an academic QA response.

[Question]
{question}

[Reference Answer]
{reference_answer}

[System Answer]
{generated_answer}

Score the system answer from 1 to 5:
5 = fully correct
4 = mostly correct with minor omissions
3 = partially correct
2 = mostly incorrect or unsupported
1 = wrong or error output

Return one digit only.
"""
    try:
        response = ai_client.chat.completions.create(
            model=DEPLOYMENT,
            messages=[
                {"role": "system", "content": "Return one digit only."},
                {"role": "user", "content": prompt},
            ],
        )
        score_str = response.choices[0].message.content.strip()
        match = re.search(r"[1-5]", score_str)
        return int(match.group()) if match else 1
    except Exception:
        return 1


def format_context(route_name, doc, meta):
    if route_name == "image":
        image_name = meta.get("image_name", "unknown_image")
        file_path = meta.get("file_path", "")
        return f"[Image Evidence] {image_name}\n[File] {file_path}\n[Context] {doc}"

    if route_name == "table":
        table_id = meta.get("table_id", "unknown_table")
        original_markdown = meta.get("original_markdown", "")
        return f"[Table Evidence] {table_id}\n[Summary] {doc}\n[Raw Table]\n{original_markdown}"

    if route_name == "text_fixed":
        source_paper = meta.get("source_paper", "unknown_paper")
        token_start = meta.get("token_start", meta.get("chunk_start", -1))
        token_count = meta.get("token_count", meta.get("chunk_token_count", meta.get("chunk_size", -1)))
        window_idx = meta.get("window_index", meta.get("chunk_index", -1))
        return (
            f"[Fixed Text Evidence] Paper: {source_paper}\n"
            f"[Window] {window_idx}\n"
            f"[Token Start] {token_start}\n"
            f"[Token Count] {token_count}\n"
            f"[Content] {doc}"
        )

    source_paper = meta.get("source_paper", "unknown_paper")
    page_num = meta.get("page_num", -1)
    section_path = meta.get("section_path", "")
    return (
        f"[Text Evidence] Paper: {source_paper}\n"
        f"[Page] {page_num}\n"
        f"[Section] {section_path}\n"
        f"[Content] {doc}"
    )


def fetch_ranked_contexts(ranked_ids, collections):
    grouped_ids = defaultdict(list)
    for doc_id in ranked_ids:
        grouped_ids[infer_collection_name(doc_id)].append(doc_id)

    payloads = {}
    for collection_name, ids in grouped_ids.items():
        collection = collections.get(collection_name)
        if collection is None or not ids:
            continue

        records = collection.get(ids=ids, include=["documents", "metadatas"])
        for doc_id, doc, meta in zip(
            records.get("ids", []),
            records.get("documents", []),
            records.get("metadatas", []),
        ):
            payloads[doc_id] = format_context(collection_name, doc or "", meta or {})

    return [payloads[doc_id] for doc_id in ranked_ids if doc_id in payloads]


def main():
    parser = argparse.ArgumentParser(description="Run end-to-end multimodal RAG evaluation.")
    parser.add_argument("--annotation-file", default="annotation_set.json")
    parser.add_argument("--output-file", default="e2e_evaluation_report.csv")
    parser.add_argument("--graph-path", default="evidence_graph.pkl")
    parser.add_argument("--graph-index", default="evidence_graph_index.json")
    parser.add_argument("--fixed-collection", default="text_db_fixed512")
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--sleep-seconds", type=float, default=1.5)
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    ai_client = build_ai_client()

    print("Starting end-to-end multimodal RAG evaluation...")
    with open(args.annotation_file, "r", encoding="utf-8") as f:
        dataset = json.load(f)["dataset"]

    print("Connecting to vector database...")
    chroma_client = chromadb.PersistentClient(path="./rag_database")
    collections = {
        "text": chroma_client.get_collection(name="text_db"),
        "image": chroma_client.get_collection(name="image_db"),
        "table": chroma_client.get_collection(name="table_db"),
    }
    try:
        fixed_collection = chroma_client.get_collection(name=args.fixed_collection)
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

    graph_retriever = EvidenceGraphRetriever(
        graph_path=args.graph_path,
        index_path=args.graph_index,
    )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading query encoder on: {device}")
    model = build_jina_clip_sentence_transformer(SentenceTransformer, torch, device=device)

    total_score = 0
    results_data = []

    for idx, item in enumerate(dataset, start=1):
        q_id = item["id"]
        question = item["question"]
        ref_answer = item["reference_answer"]

        print(f"\n[{idx}/{len(dataset)}] Evaluating {q_id}")

        with torch.no_grad():
            q_vec = model.encode(question).tolist()

        routing_decision = route_query(question)
        route_name = routing_decision["route"]
        route_config = RELAXED_ROUTING_TABLE[route_name]

        route_bundle = vector_rrf_search(
            query=question,
            q_vec=q_vec,
            route_config=route_config,
            collections=collections,
            query_route=route_name,
            keyword_bonus_fn=get_keyword_bonus,
        )

        if route_name == "cross-page":
            graph_bundle = graph_retriever.retrieve(
                query=question,
                q_type=route_name,
                q_vec=q_vec,
                collections=collections,
                route_config=route_config,
                top_k=args.top_k,
                vector_bundle=route_bundle,
                keyword_bonus_fn=get_keyword_bonus,
            )
            ranked_ids = graph_bundle["top_ids"]
            graph_used = bool(graph_bundle["graph_used"])
        else:
            ranked_ids = route_bundle["sorted_ids"][: args.top_k]
            graph_used = False

        context_blocks = fetch_ranked_contexts(ranked_ids, collections)
        context_str = "\n\n".join(context_blocks)

        generated_answer = generate_answer(ai_client, question, context_str)
        score = llm_judge(ai_client, question, ref_answer, generated_answer)
        total_score += score

        print(
            f"Route: {route_name} | Source: {routing_decision['source']} | "
            f"Fallback: {routing_decision['used_fallback']} | Graph: {graph_used}"
        )
        print(f"Judge score: {score}/5")

        results_data.append(
            {
                "Question_ID": q_id,
                "Question_Type": item.get("type", ""),
                "Route": route_name,
                "Routing_Source": routing_decision["source"],
                "Fallback": int(routing_decision["used_fallback"]),
                "Graph_Used": int(graph_used),
                "Reference": ref_answer,
                "Generated": generated_answer,
                "LLM_Score": score,
            }
        )

        time.sleep(args.sleep_seconds)

    avg_score = total_score / max(len(dataset), 1)
    print("\n" + "=" * 70)
    print("E2E generation evaluation complete")
    print(f"Average LLM-as-a-Judge score: {avg_score:.2f} / 5.0")
    print("=" * 70)

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Question_ID",
                "Question_Type",
                "Route",
                "Routing_Source",
                "Fallback",
                "Graph_Used",
                "Reference",
                "Generated",
                "LLM_Score",
            ],
        )
        writer.writeheader()
        writer.writerows(results_data)

    print(f"Detailed E2E report written to: {output_path}")


if __name__ == "__main__":
    main()
