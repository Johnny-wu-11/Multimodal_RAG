import os
import subprocess
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

def batch_parse_pdfs():
    input_dir = "data"
    output_dir = "data/marker_output"
    
    if not os.path.exists(input_dir):
        print(f"❌ 找不到输入目录: {input_dir}。请先创建该目录并放入 PDF。")
        return

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 扫描目录下所有的 pdf 文件
    pdf_files = [f for f in os.listdir(input_dir) if f.lower().endswith(".pdf")]
    
    if not pdf_files:
        print(f"⚠️ 在 {input_dir} 文件夹中没有找到任何 PDF 文件。")
        return

    print(f"📦 共检测到 {len(pdf_files)} 个 PDF 文件，准备启动批量解析流水线...")
    print("=" * 60)

    for i, pdf in enumerate(pdf_files, 1):
        pdf_path = os.path.join(input_dir, pdf)
        # 提取不带后缀的文件名，用于检查是否已经解析过
        folder_name = pdf.replace(".pdf", "")
        check_path = os.path.join(output_dir, folder_name)
        
        # 智能化：如果发现这个文件夹已经存在，说明之前解析过了，直接跳过，节省时间
        if os.path.exists(check_path):
            print(f"⏩ [{i}/{len(pdf_files)}] {pdf} 已经解析过，自动跳过。")
            continue
            
        print(f"⏳ [{i}/{len(pdf_files)}] 正在高能解析: {pdf} ...")
        
        # 使用参数列表执行，避免文件名中的特殊字符影响命令解析
        try:
            subprocess.run(
                ["marker_single", pdf_path, "--output_dir", output_dir],
                check=True,
            )
            print(f"✅ {pdf} 解析成功！\n")
        except subprocess.CalledProcessError as e:
            print(f"❌ {pdf} 解析失败，跳过处理下一个。报错信息: {e}\n")

    print("🎉 所有 PDF 文档的批量多模态解析任务圆满完成！")

if __name__ == "__main__":
    batch_parse_pdfs()
