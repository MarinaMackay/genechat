#!/usr/bin/env python3
"""
基因下载进度监控脚本
"""

import json
import os
import time
from datetime import datetime

def monitor_download_progress():
    progress_file = "data/ncbi_genes/download_progress.json"
    log_file = "gene_download.log"

    while True:
        # 读取改进版的进度文件
        improved_progress_file = "data/ncbi_genes/improved_download_progress.json"
        original_progress_file = progress_file

        progress = None
        output_file = None
        total_genes = 50248

        # 优先读取改进版的进度文件
        if os.path.exists(improved_progress_file):
            with open(improved_progress_file, 'r') as f:
                progress = json.load(f)
            output_file = "data/ncbi_genes/gene_triplets_improved.json"
        # 备选：读取原始进度文件
        elif os.path.exists(original_progress_file):
            with open(original_progress_file, 'r') as f:
                progress = json.load(f)
            output_file = "data/ncbi_genes/gene_triplets_complete.json"

        if progress:
            completed = len(progress.get('completed_gene_ids', []))
            failed = len(progress.get('failed_gene_ids', []))
            triplets = progress.get('gene_triplets', [])

            # 如果有start_time，计算已用时间
            elapsed_time = ""
            if progress.get('start_time'):
                start_time = datetime.strptime(progress['start_time'], '%Y-%m-%d %H:%M:%S')
                elapsed = datetime.now() - start_time
                hours = int(elapsed.total_seconds() // 3600)
                minutes = int((elapsed.total_seconds() % 3600) // 60)
                elapsed_time = f" (已用时: {hours:02d}:{minutes:02d})"

            print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]")
            print(f"✅ 已完成: {completed:,} 个基因")
            print(f"❌ 失败: {failed:,} 个基因")
            print(f"📊 成功率: {completed/(completed+failed)*100:.1f}%" if (completed+failed) > 0 else "📊 成功率: 计算中...")
            print(f"📁 已生成数据: {len(triplets):,} 个基因数据")
            print(f"⏱️ {elapsed_time}")

            # 检查输出文件大小
            if os.path.exists(output_file):
                file_size = os.path.getsize(output_file)
                print(f"💾 输出文件大小: {file_size/1024/1024:.1f} MB")

        # 读取改进版日志文件的最后几行
        improved_log_file = "improved_gene_download.log"
        if os.path.exists(improved_log_file):
            with open(improved_log_file, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
                if lines:
                    # 获取最后5行，筛选重要的信息
                    last_lines = lines[-5:]
                    print("\n最新状态:")
                    for line in last_lines:
                        line_text = line.strip()
                        # 显示关键信息：进度、完成、失败、选择accession等
                        if any(keyword in line_text for keyword in [
                            "步骤", "完成", "失败", "个基因", "保存", "accession", "下载", "处理基因"
                        ]):
                            print(f"  {line_text}")
        # 备选：读取原始日志
        elif os.path.exists(log_file):
            with open(log_file, 'rb') as f:
                lines = f.readlines()
                if lines:
                    last_lines = lines[-3:]
                    print("\n最新日志:")
                    for line in last_lines:
                        try:
                            print(f"  {line.decode('utf-8').strip()}")
                        except:
                            pass

        print("\n" + "="*50)
        time.sleep(30)  # 每30秒更新一次，更频繁

if __name__ == "__main__":
    print("开始监控基因下载进度...")
    print("按 Ctrl+C 停止监控")
    try:
        monitor_download_progress()
    except KeyboardInterrupt:
        print("\n监控已停止")