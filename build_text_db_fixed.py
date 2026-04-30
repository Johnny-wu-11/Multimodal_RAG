import argparse
import io
import json
import os
import sys
import warnings
from pathlib import Path

import chromadb
import torch
from sentence_transformers import SentenceTransformer


warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


def resolve_marker_root():
    for candidate in (Path("data") / "marker_output", Path("marker_output")):
        if candidate.exists():
            return candidate
    return Path("marker_output")


def iter_papers(marker_root):
    return sorted(
        path.name
        for path in marker_root.iterdir()
        if path.is_dir()
    )


def load_paper_filter(papers, papers_file):
    result = set()
    if papers:
        result.update(papers)
    if papers_file:
        for line in Path(papers_file).read_text(encoding="utf-8").splitlines():
            paper = line.strip()
            if paper:
                result.add(paper)
    return result


def normalize_text(text):
    return " ".join(text.split())


def split_fixed_windows(text, window_tokens=512, overlap_tokens=128):
    tokens = text.split()
    if not tokens:
        return []

    step = max(1, window_tokens - overlap_tokens)
    chunks = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + window_tokens]
        if not window:
            continue
        chunks.append(
            {
                "text": " ".join(window),
                "token_start": start,
                "token_count": len(window),
            }
        )
        if start + window_tokens >= len(tokens):
            break
    return chunks


def encode_with_adaptive_batch_size(model, documents, initial_batch_size):
    batch_size = max(1, initial_batch_size)

    while True:
        try:
            embeddings = []
            for start in range(0, len(documents), batch_size):
                batch_docs = documents[start : start + batch_size]
                batch_embeddings = model.encode(
                    batch_docs,
                    batch_size=batch_size,
                    show_progress_bar=True,
                )
                embeddings.extend(batch_embeddings.tolist())

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            return embeddings, batch_size
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise

            next_batch_size = max(1, batch_size // 2)
            print(
                f"CUDA OOM at batch_size={batch_size}; retrying with batch_size={next_batch_size}"
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            batch_size = next_batch_size


def main():
    parser = argparse.ArgumentParser(description="Build a fixed-window text-only baseline collection.")
    parser.add_argument("--collection-name", default="text_db_fixed512")
    parser.add_argument("--marker-root", default="")
    parser.add_argument("--window-tokens", type=int, default=512)
    parser.add_argument("--overlap-tokens", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--manifest-output", default="data/text_chunk_manifest_fixed512.json")
    parser.add_argument("--papers", nargs="*", default=None)
    parser.add_argument("--papers-file", default="")
    args = parser.parse_args()

    marker_root = Path(args.marker_root) if args.marker_root else resolve_marker_root()
    if not marker_root.exists():
        raise FileNotFoundError(f"Marker root not found: {marker_root}")

    chroma_client = chromadb.PersistentClient(path="./rag_database")
    try:
        chroma_client.delete_collection(name=args.collection_name)
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=args.collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = SentenceTransformer(
        "jinaai/jina-clip-v1",
        trust_remote_code=True,
        model_kwargs={"torch_dtype": torch.float32},
        device=device,
    )

    manifest_entries = []
    total_chunks = 0
    papers = iter_papers(marker_root)
    paper_filter = load_paper_filter(args.papers, args.papers_file)
    if paper_filter:
        papers = [paper for paper in papers if paper in paper_filter]
    print(f"Building {args.collection_name} from {len(papers)} papers...")

    for paper in papers:
        md_path = marker_root / paper / f"{paper}.md"
        if not md_path.exists():
            continue

        raw_text = md_path.read_text(encoding="utf-8", errors="replace")
        normalized = normalize_text(raw_text)
        chunks = split_fixed_windows(
            normalized,
            window_tokens=args.window_tokens,
            overlap_tokens=args.overlap_tokens,
        )
        if not chunks:
            continue

        documents = [chunk["text"] for chunk in chunks]
        ids = [f"{paper}_fixed_chunk_{idx}" for idx in range(len(chunks))]
        metadatas = []
        for idx, chunk in enumerate(chunks):
            metadatas.append(
                {
                    "source_paper": paper,
                    "chunk_index": idx,
                    "token_start": chunk["token_start"],
                    "token_count": chunk["token_count"],
                    "window_tokens": args.window_tokens,
                    "overlap_tokens": args.overlap_tokens,
                }
            )
            manifest_entries.append(
                {
                    "chunk_id": ids[idx],
                    "source_paper": paper,
                    "chunk_index": idx,
                    "token_start": chunk["token_start"],
                    "token_count": chunk["token_count"],
                    "preview": chunk["text"][:240],
                }
            )

        print(f"Encoding {paper}: {len(documents)} chunks")
        embeddings, used_batch_size = encode_with_adaptive_batch_size(
            model,
            documents,
            initial_batch_size=args.batch_size,
        )
        if used_batch_size != args.batch_size:
            print(f"Encoded {paper} with reduced batch size: {used_batch_size}")

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        total_chunks += len(ids)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    manifest_path = Path(args.manifest_output)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest_entries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Built {args.collection_name} with {total_chunks} chunks")
    print(f"Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
