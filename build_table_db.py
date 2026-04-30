import json
import os
import sys
import io
import torch
import chromadb
from sentence_transformers import SentenceTransformer

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# 1. 初始化 ChromaDB (统一技术栈！)
print("正在连接本地 ChromaDB 数据库...")
chroma_client = chromadb.PersistentClient(path="./rag_database")
try:
    chroma_client.delete_collection(name="table_db")
    print("🧹 已清理旧的 table_db 集合。")
except Exception:
    pass

# 获取或创建表格集合
table_collection = chroma_client.get_or_create_collection(
    name="table_db",
    metadata={"hnsw:space": "cosine"},
)

# 2. 加载 Jina 模型
print("🧠 正在加载 jina-clip-v1 ...")
model = SentenceTransformer('jinaai/jina-clip-v1', trust_remote_code=True, model_kwargs={"torch_dtype": torch.float32})

# 3. 读取表格摘要数据
input_file = "data/tables_with_summaries.json"
if not os.path.exists(input_file):
    print(f"❌ 找不到文件: {input_file}")
    exit()

with open(input_file, 'r', encoding='utf-8') as f:
    papers_data = json.load(f)

# 准备存入 ChromaDB 的数据桶
docs = []
metadatas = []
ids = []
embeddings = []

for paper_name, tables in papers_data.items():
    print(f"📦 正在向量化 {paper_name} 的表格摘要...")
    for table in tables:
        summary = table.get('summary', '').strip()
        if not summary:
            print(f"⚠️ 跳过空摘要表格: {table.get('table_id', 'unknown_table_id')}")
            continue

        # 获取摘要的向量
        vector = model.encode(summary).tolist()
        
        docs.append(summary)
        embeddings.append(vector)
        ids.append(table['table_id'])
        metadatas.append({
            "source_paper": paper_name,
            "table_id": table['table_id'],
            "original_markdown": table['original_markdown']
        })

# 4. 批量存入 ChromaDB
if ids:
    table_collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=docs,
        metadatas=metadatas
    )
    print(f"🎉 表格向量库 (ChromaDB) 构建完成！共存入 {len(ids)} 个表格。")
else:
    print("没有找到要存入的表格数据。")
