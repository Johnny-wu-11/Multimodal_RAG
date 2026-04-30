import os
import re
import sys
import io
import chromadb
import numpy as np
from PIL import Image
from transformers import AutoModel

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


def resolve_marker_root():
    candidates = ["data/marker_output", "marker_output"]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return candidates[0]

def to_numpy(x):
    """兼容 torch tensor / numpy / list，统一转 numpy.ndarray"""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    elif not isinstance(x, np.ndarray):
        x = np.array(x)
    return x.astype(np.float32).flatten()

def l2_normalize(x):
    x = to_numpy(x)
    norm = np.linalg.norm(x)
    if norm < 1e-12:
        return x
    return x / norm

def extract_image_context(md_path, image_filename, window=1):
    """
    在 Marker 生成的 markdown 中，找到包含该图片文件名的段落，
    再取前后若干段作为上下文文本。
    """
    if not os.path.exists(md_path):
        return ""

    with open(md_path, "r", encoding="utf-8") as f:
        content = f.read()

    chunks = [c.strip() for c in content.split("\n\n") if c.strip()]
    hit_indices = []

    for i, chunk in enumerate(chunks):
        if image_filename in chunk:
            hit_indices.append(i)

    if not hit_indices:
        return ""

    texts = []
    for idx in hit_indices:
        start = max(0, idx - window)
        end = min(len(chunks), idx + window + 1)
        local_chunks = chunks[start:end]

        for c in local_chunks:
            c = re.sub(r'!\[.*?\]\((.*?)\)', r'[IMAGE:\1]', c)
            texts.append(c)

    seen = set()
    dedup = []
    for t in texts:
        if t not in seen:
            dedup.append(t)
            seen.add(t)

    return "\n".join(dedup)

def build_jina_image_db():
    print("初始化向量数据库...")
    chroma_client = chromadb.PersistentClient(path="./rag_database")

    try:
        chroma_client.delete_collection("image_db")
        print("🗑️ 已删除旧的 image_db")
    except Exception:
        print("ℹ️ 未找到旧的 image_db，继续创建")

    image_collection = chroma_client.get_or_create_collection(
        name="image_db",
        metadata={"hnsw:space": "cosine"}
    )

    print("🧠 正在加载 jina-clip-v1 ...")
    model = AutoModel.from_pretrained("jinaai/jina-clip-v1", trust_remote_code=True)

    marker_root = resolve_marker_root()
    if not os.path.exists(marker_root):
        print(f"❌ 找不到目录: {marker_root}")
        return
    
    base_dir = marker_root
    paper_names = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]
    print(f"📦 共检测到 {len(paper_names)} 篇论文准备入库：{paper_names}")

    total_added = 0

    # 融合权重：图片 0.7，上下文文本 0.3
    image_weight = 0.7
    text_weight = 0.3

    for paper in paper_names:
        image_dir = os.path.join(marker_root, paper)
        md_path = os.path.join(marker_root, paper, f"{paper}.md")

        print(f"\n🚀 处理 {paper}")

        for filename in os.listdir(image_dir):
            if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            image_path = os.path.join(image_dir, filename)

            try:
                # 1) 图片向量
                image = Image.open(image_path).convert("RGB")
                image_emb = l2_normalize(model.encode_image(image))

                # 2) 找上下文文本
                context_text = extract_image_context(md_path, filename, window=1)
                if not context_text.strip():
                    context_text = f"source_paper: {paper}\nimage_name: {filename}"

                desc_text = (
                    f"source_paper: {paper}\n"
                    f"image_name: {filename}\n"
                    f"context:\n{context_text}"
                )

                # 3) 上下文文本向量
                text_emb = l2_normalize(model.encode_text([desc_text])[0])

                # 4) 真正参与检索的融合向量
                fused_emb = l2_normalize(image_weight * image_emb + text_weight * text_emb)

                unique_id = f"{paper}_{filename}"

                image_collection.add(
                    ids=[unique_id],
                    embeddings=[fused_emb.tolist()],
                    documents=[desc_text],
                    metadatas=[{
                        "file_path": image_path,
                        "source_paper": paper,
                        "image_name": filename,
                        "image_weight": image_weight,
                        "text_weight": text_weight
                    }]
                )

                total_added += 1
                print(f"✅ 入库: {unique_id}")

            except Exception as e:
                print(f"❌ 处理 {image_path} 失败: {e}")

    print(f"\n🎉 融合增强版 image_db 构建完成，共入库 {total_added} 张图！")

if __name__ == "__main__":
    build_jina_image_db()
