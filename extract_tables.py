import re
import os
import json
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


def resolve_marker_root():
    candidates = ["data/marker_output", "marker_output"]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return candidates[0]

def extract_tables_from_md(md_file_path):
    """从 Markdown 文件中精确提取表格，并做初步的脏数据过滤"""
    if not os.path.exists(md_file_path):
        print(f"❌ 找不到文件: {md_file_path}")
        return []

    with open(md_file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 我们的核心正则表达式
    pattern = re.compile(r'(?:^[ \t]*\|.*\|[ \t]*\r?\n)+', re.MULTILINE)
    raw_blocks = pattern.findall(content + "\n") # 加 \n 防止文件末尾无换行
    
    # Python 逻辑过滤：需要满足 markdown 表格分割线，并且至少有一行实际数据
    cleaned_tables = []
    for block in raw_blocks:
        compact = block.replace(' ', '')
        if '|-' not in compact:
            continue

        lines = [line for line in block.strip().split('\n') if line.strip()]
        if len(lines) <= 2:
            continue
        cleaned_tables.append(block.strip())
             
    return cleaned_tables

if __name__ == "__main__":
    base_dir = resolve_marker_root()
    files_to_process = {}
    
    # 自动扫描 marker_output 目录，找到所有的 md 文件
    if os.path.exists(base_dir):
        for paper_name in os.listdir(base_dir):
            paper_dir = os.path.join(base_dir, paper_name)
            if os.path.isdir(paper_dir):
                md_path = os.path.join(paper_dir, f"{paper_name}.md")
                if os.path.exists(md_path):
                    files_to_process[paper_name] = md_path
                    
    print(f"📦 共检测到 {len(files_to_process)} 篇论文准备提取表格！源目录: {base_dir}\n")
    
    all_extracted_data = {}

    for paper_name, md_path in files_to_process.items():
        print(f"=== 开始解析 {paper_name} ===")
        tables = extract_tables_from_md(md_path)
        if tables: # 只有提取到表格才存入
            all_extracted_data[paper_name] = tables
            print(f"✅ 在 {paper_name} 中清洗后提取到 {len(tables)} 个有效表格！\n")
        else:
            print(f"⚠️ {paper_name} 中没有发现表格或解析失败。\n")

    # 保存 JSON
    output_json_path = "data/extracted_tables.json"
    # 确保 data 目录存在
    os.makedirs("data", exist_ok=True)
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(all_extracted_data, f, ensure_ascii=False, indent=4)
        
    print(f"🎉 所有表格已成功保存至：{output_json_path}")
