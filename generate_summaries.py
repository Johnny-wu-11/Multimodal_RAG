import os
import json
import sys
import io
from openai import AzureOpenAI

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ==========================================
# 1. 配置 Azure OpenAI 客户端
# ==========================================
endpoint = os.getenv(
    "AZURE_OPENAI_ENDPOINT",
    "https://jiaxi-mcsi3q1s-eastus2.cognitiveservices.azure.com/",
)
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.2-chat")
subscription_key = os.getenv("AZURE_OPENAI_API_KEY", "apikey").strip()
api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")

INVALID_TABLE_SENTINEL = "无效表格"
SUMMARY_FAILED_SENTINEL = "__SUMMARY_FAILED__"

client = None
if subscription_key and subscription_key.lower() != "apikey":
    client = AzureOpenAI(
        api_version=api_version,
        azure_endpoint=endpoint,
        api_key=subscription_key,
    )

def get_table_summary(table_markdown):
    """
    核心函数：给大模型输入表格，返回摘要或过滤信号
    """
    prompt = f"""
    你是一个严谨的 AI 算法研究员与数据清洗专家。请分析以下学术论文的 Markdown 表格数据：
    
    1. 如果这个表格看起来没有实际学术对比意义（例如：它是解析错误的乱码、纯数学公式拼凑、只有一两个无意义单词），请直接且只输出“无效表格”四个字，不要做任何多余解释。
    2. 如果它是一个正常的数据表格，请用一段通俗易懂的文字（100-200字左右）总结其核心内容。必须指明它在对比什么，并提取出 1-2 个最优数据或核心结论。摘要中不要出现 Markdown 符号。
    
    表格原始数据：
    {table_markdown}
    """
    
    if client is None:
        print("❌ Azure OpenAI 尚未正确配置，当前表格摘要任务将被跳过。")
        return SUMMARY_FAILED_SENTINEL

    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a helpful data analyst assistant."},
                {"role": "user", "content": prompt}
            ],
            model=deployment,
            stream=False,
            temperature=0.0,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"❌ API 调用失败: {e}")
        return SUMMARY_FAILED_SENTINEL

# ==========================================
# 2. 批量处理与数据组装
# ==========================================
def main():
    input_file = "data/extracted_tables.json"
    output_file = "data/tables_with_summaries.json"
    failure_log_file = "data/table_summary_failures.json"

    if client is None:
        print("❌ 未检测到有效的 Azure OpenAI 配置。请先设置环境变量 AZURE_OPENAI_API_KEY。")
        return
    
    if not os.path.exists(input_file):
        print(f"找不到输入文件: {input_file}，请先运行 Step 2（extract_tables.py）！")
        return
        
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    final_database = {}
    failed_tables = []
    
    for paper_name, tables in data.items():
        print(f"\n📂 开始处理论文: {paper_name} (共 {len(tables)} 个原始表格)")
        final_database[paper_name] = []
        
        for index, table_md in enumerate(tables):
            print(f"  ⏳ 正在分析第 {index + 1} 个表格...")
            summary = get_table_summary(table_md)
            
            # 【过滤魔法】：LLM 说是无效表格，直接丢弃
            if summary == SUMMARY_FAILED_SENTINEL:
                print(f"  ⚠️ 第 {index + 1} 个表格摘要生成失败，已跳过，避免污染向量库。")
                failed_tables.append({
                    "paper_name": paper_name,
                    "table_index": index + 1,
                    "reason": "summary_generation_failed",
                })
                continue

            if INVALID_TABLE_SENTINEL in summary:
                print(f"  🗑️ 发现解析噪音，已自动丢弃第 {index + 1} 个表格。")
                continue
                
            # 如果是有效表格，则保存摘要和原始数据
            print(f"  ✅ 成功生成摘要！")
            table_entry = {
                "table_id": f"{paper_name}_table_{index + 1}",
                "original_markdown": table_md, 
                "summary": summary             
            }
            final_database[paper_name].append(table_entry)
            
    # 写入最终的 JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(final_database, f, ensure_ascii=False, indent=4)

    if failed_tables:
        with open(failure_log_file, 'w', encoding='utf-8') as f:
            json.dump(failed_tables, f, ensure_ascii=False, indent=4)
        print(f"⚠️ 有 {len(failed_tables)} 个表格摘要失败，详情已写入：{failure_log_file}")
        
    print(f"\n🎉 大功告成！清洗后的表格摘要和原始数据已打包存入：{output_file}")

if __name__ == "__main__":
    main()
