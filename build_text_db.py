import json
import os
import re
import sys
import io
import warnings

import chromadb
import torch
from sentence_transformers import SentenceTransformer

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

MANUAL_METADATA_FILE = "data/manual_chunk_metadata.json"
MANIFEST_OUTPUT_FILE = "data/text_chunk_manifest.json"


def resolve_marker_root():
    candidates = ["data/marker_output", "marker_output"]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return candidates[0]


def split_long_text(text, max_length=800, overlap=150):
    """长文本切分，同时保留重叠上下文。"""
    pieces = []
    start = 0
    while start < len(text):
        end = start + max_length
        pieces.append(text[start:end])
        if end >= len(text):
            break
        start += max(1, max_length - overlap)
    return pieces


def extract_ref_ids(text):
    """提取图表/章节引用，供后续轻量跨页图使用。"""
    patterns = [
        r"(?:figure|fig\.?)\s*\d+",
        r"(?:table)\s*\d+",
        r"(?:图)\s*\d+",
        r"(?:表)\s*\d+",
        r"(?:section)\s*\d+(?:\.\d+)*",
        r"第\s*\d+(?:\.\d+)*\s*节",
    ]

    refs = []
    for pattern in patterns:
        refs.extend(re.findall(pattern, text, flags=re.IGNORECASE))

    deduped = []
    seen = set()
    for ref in refs:
        normalized = re.sub(r"\s+", " ", ref.strip())
        key = normalized.lower()
        if key not in seen:
            deduped.append(normalized)
            seen.add(key)
    return deduped


def extract_caption(text):
    """提取段落中的 caption 候选。"""
    for line in text.splitlines():
        line = line.strip()
        if re.match(r"^(figure|fig\.?|table|图|表)\s*\d+", line, flags=re.IGNORECASE):
            return line[:500]
    return ""


def infer_chunk_type(text):
    """用简单规则推断 chunk 类型。"""
    stripped = text.strip()
    if re.search(r"(?:^|\n)\s*\|.*\|", stripped) and "|-" in stripped.replace(" ", ""):
        return "table"
    if re.search(r"!\[.*?\]\((.*?)\)", stripped):
        return "figure"
    if re.search(r"^(figure|fig\.?|table|图|表)\s*\d+", stripped, flags=re.IGNORECASE):
        if re.match(r"^(table|表)\s*\d+", stripped, flags=re.IGNORECASE):
            return "table"
        return "figure"
    return "text"


def build_structured_chunks(content, max_length=800, overlap=150):
    """
    从 Markdown 中提取带结构信息的文本块。
    当前以启发式方式保留 section_path/caption/ref_ids；
    page_num 由后续手工标注文件补充或覆盖。
    """
    lines = content.splitlines()
    section_stack = []
    block_lines = []
    block_section = []
    structured_chunks = []

    def flush_block():
        nonlocal block_lines, block_section
        if not block_lines:
            return

        block_text = "\n".join(block_lines).strip()
        block_lines = []
        if len(block_text) < 20:
            block_section = []
            return

        section_path = " > ".join(block_section) if block_section else ""
        ref_ids = extract_ref_ids(block_text)
        chunk_type = infer_chunk_type(block_text)
        caption = extract_caption(block_text)

        for part_index, part_text in enumerate(split_long_text(block_text, max_length=max_length, overlap=overlap)):
            structured_chunks.append(
                {
                    "text": part_text,
                    "type": chunk_type,
                    "section_path": section_path,
                    "caption": caption,
                    "ref_ids": ref_ids,
                    "part_index": part_index,
                }
            )
        block_section = []

    for raw_line in lines:
        line = raw_line.rstrip()
        stripped = line.strip()
        heading_match = re.match(r"^(#{1,6})\s+(.*)", stripped)

        if heading_match:
            flush_block()
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            section_stack = section_stack[: level - 1] + [title]
            continue

        if not stripped:
            flush_block()
            continue

        if not block_section:
            block_section = list(section_stack)
        block_lines.append(line)

    flush_block()
    return structured_chunks


def load_manual_metadata():
    if not os.path.exists(MANUAL_METADATA_FILE):
        return {}

    with open(MANUAL_METADATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def get_manual_override(manual_metadata, paper, chunk_id, chunk_index):
    paper_data = manual_metadata.get(paper, {})

    if isinstance(paper_data, list):
        for item in paper_data:
            if item.get("chunk_id") == chunk_id or item.get("chunk_index") == chunk_index:
                return item
        return {}

    if isinstance(paper_data, dict):
        if chunk_id in paper_data:
            return paper_data[chunk_id]
        if str(chunk_index) in paper_data:
            return paper_data[str(chunk_index)]

    return {}


def safe_page_num(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def build_text_database_v2():
    print("正在连接本地 ChromaDB 数据库...")
    chroma_client = chromadb.PersistentClient(path="./rag_database")

    collection_name = "text_db"
    try:
        chroma_client.delete_collection(name=collection_name)
        print(f"🧹 已清理旧的 {collection_name} 集合。")
    except Exception:
        pass

    text_collection = chroma_client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    print("🧠 正在加载 jina-clip-v1 ...")
    model = SentenceTransformer(
        "jinaai/jina-clip-v1",
        trust_remote_code=True,
        model_kwargs={"torch_dtype": torch.float32},
    )

    base_dir = resolve_marker_root()
    if not os.path.exists(base_dir):
        print(f"❌ 找不到目录: {base_dir}")
        return

    manual_metadata = load_manual_metadata()
    paper_names = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]
    print(f"📦 共检测到 {len(paper_names)} 篇论文准备入库：{paper_names}")

    manifest_entries = []

    for paper in paper_names:
        md_file_path = os.path.join(base_dir, paper, f"{paper}.md")

        if not os.path.exists(md_file_path):
            print(f"❌ 找不到文件 {md_file_path}")
            continue

        print(f"\n📖 开始读取文档: {paper}")
        with open(md_file_path, "r", encoding="utf-8") as f:
            content = f.read()

        structured_chunks = build_structured_chunks(content, max_length=800, overlap=150)
        print(f"✂️ [{paper}] 提取出 {len(structured_chunks)} 个结构化知识块，正在向量化入库...")

        documents = []
        metadatas = []
        ids = []
        embeddings = []

        for i, chunk_info in enumerate(structured_chunks):
            chunk_id = f"{paper}_chunk_{i}"
            manual_override = get_manual_override(manual_metadata, paper, chunk_id, i)

            chunk_text = chunk_info["text"]
            safe_chunk = chunk_text.replace("http://", "URL_").replace("https://", "URL_")

            page_num = safe_page_num(manual_override.get("page_num", -1))
            chunk_type = manual_override.get("type", chunk_info["type"])
            section_path = manual_override.get("section_path", chunk_info["section_path"])
            caption = manual_override.get("caption", chunk_info["caption"])
            ref_ids = manual_override.get("ref_ids", chunk_info["ref_ids"])
            if isinstance(ref_ids, str):
                ref_ids = [ref_ids] if ref_ids else []

            with torch.no_grad():
                try:
                    chunk_vector = model.encode(safe_chunk).tolist()
                except Exception as e:
                    print(f"\n⚠️ 跳过一个无法编码的文本块 [{chunk_id}]，报错: {e}")
                    continue

            documents.append(safe_chunk)
            embeddings.append(chunk_vector)
            ids.append(chunk_id)
            metadatas.append(
                {
                    "source_paper": paper,
                    "chunk_index": i,
                    "page_num": page_num,
                    "type": str(chunk_type),
                    "section_path": str(section_path)[:500],
                    "caption": str(caption)[:500],
                    "ref_ids": " | ".join(ref_ids)[:1000],
                    "part_index": int(chunk_info["part_index"]),
                }
            )

            manifest_entries.append(
                {
                    "chunk_id": chunk_id,
                    "source_paper": paper,
                    "chunk_index": i,
                    "page_num": page_num,
                    "type": str(chunk_type),
                    "section_path": section_path,
                    "caption": caption,
                    "ref_ids": ref_ids,
                    "preview": chunk_text[:240],
                }
            )

            if torch.cuda.is_available() and (i + 1) % 50 == 0:
                torch.cuda.empty_cache()

        if ids:
            text_collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            print(f"✅ [{paper}] 入库完成！")
        else:
            print(f"⚠️ [{paper}] 没有可入库的文本块。")

    os.makedirs("data", exist_ok=True)
    with open(MANIFEST_OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest_entries, f, ensure_ascii=False, indent=4)
    print(f"🧾 文本块清单已导出：{MANIFEST_OUTPUT_FILE}")


if __name__ == "__main__":
    build_text_database_v2()
    print("\n🎉 结构化文本向量库构建完毕！")
