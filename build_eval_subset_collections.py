import argparse
import json
from pathlib import Path

import chromadb


def load_eval_papers(annotation_file):
    dataset = json.loads(Path(annotation_file).read_text(encoding="utf-8"))["dataset"]
    papers = set()
    for item in dataset:
        papers.update(item.get("source_papers", []))
    return sorted(papers)


def copy_subset_collection(client, source_name, target_name, papers, scan_batch_size=256, write_batch_size=128):
    try:
        client.delete_collection(name=target_name)
    except Exception:
        pass

    source = client.get_collection(name=source_name)
    target = client.create_collection(name=target_name, metadata={"hnsw:space": "cosine"})
    total = source.count()
    copied = 0
    offset = 0
    ids = []
    documents = []
    metadatas = []
    embeddings = []

    def flush():
        nonlocal copied, ids, documents, metadatas, embeddings
        if not ids:
            return
        target.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        copied += len(ids)
        print(f"{source_name} -> {target_name}: copied {copied} records")
        ids = []
        documents = []
        metadatas = []
        embeddings = []

    while offset < total:
        records = source.get(
            include=["documents", "metadatas", "embeddings"],
            limit=scan_batch_size,
            offset=offset,
        )
        batch_count = len(records["ids"])
        if batch_count == 0:
            break

        for doc_id, doc, meta, emb in zip(
            records["ids"],
            records["documents"],
            records["metadatas"],
            records["embeddings"],
        ):
            if (meta or {}).get("source_paper") not in papers:
                continue
            ids.append(doc_id)
            documents.append(doc)
            metadatas.append(meta)
            embeddings.append(emb)
            if len(ids) >= write_batch_size:
                flush()

        offset += batch_count

    flush()
    print(f"{source_name} -> {target_name}: done, {copied} records total")


def main():
    parser = argparse.ArgumentParser(description="Build subset collections for evaluation papers.")
    parser.add_argument("--annotation-file", default="annotation_set_v2.json")
    parser.add_argument("--papers-file", default="results/minimal_closure/eval_papers.txt")
    parser.add_argument("--scan-batch-size", type=int, default=256)
    parser.add_argument("--write-batch-size", type=int, default=128)
    args = parser.parse_args()

    papers = load_eval_papers(args.annotation_file)
    papers_file = Path(args.papers_file)
    papers_file.parent.mkdir(parents=True, exist_ok=True)
    papers_file.write_text("\n".join(papers) + "\n", encoding="utf-8")
    print(f"Wrote eval paper list to: {papers_file}")

    client = chromadb.PersistentClient(path="./rag_database")
    copy_subset_collection(
        client,
        "text_db",
        "text_db_eval16",
        papers,
        scan_batch_size=args.scan_batch_size,
        write_batch_size=args.write_batch_size,
    )
    copy_subset_collection(
        client,
        "text_db_fixed512",
        "text_db_fixed512_eval16",
        papers,
        scan_batch_size=args.scan_batch_size,
        write_batch_size=args.write_batch_size,
    )
    copy_subset_collection(
        client,
        "image_db",
        "image_db_eval16",
        papers,
        scan_batch_size=args.scan_batch_size,
        write_batch_size=args.write_batch_size,
    )
    copy_subset_collection(
        client,
        "table_db",
        "table_db_eval16",
        papers,
        scan_batch_size=args.scan_batch_size,
        write_batch_size=args.write_batch_size,
    )


if __name__ == "__main__":
    main()
