#!/usr/bin/env python3
"""
改进的基因数据下载脚本

修复了原脚本的问题：
1. 修复了XML解析问题，正确提取genomic accession
2. 增强了错误处理，防止管道破裂
3. 添加了更好的进度跟踪和恢复机制
4. 优化了网络请求重试策略

使用方法:
    python scripts/improved_gene_downloader.py --email your_email@example.com --limit 1000
"""

import argparse
import logging
import sys
import json
import time
import signal
import traceback
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm
import signal

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

# 直接导入ncbi_processor模块，避免通过__init__.py导入torch
import importlib.util
spec = importlib.util.spec_from_file_location(
    "ncbi_processor",
    Path(__file__).parent.parent / "data" / "ncbi_processor.py"
)
ncbi_processor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ncbi_processor)

NCBIGeneProcessor = ncbi_processor.NCBIGeneProcessor
NCBIConfig = ncbi_processor.NCBIConfig
GeneTriplet = ncbi_processor.GeneTriplet
from Bio import Entrez
from urllib.error import URLError, HTTPError
import socket

# 全局标志用于优雅退出
shutdown_flag = False

def signal_handler(signum, frame):
    global shutdown_flag
    print(f"\n收到信号 {signum}，准备优雅退出...")
    shutdown_flag = True

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

# 配置日志
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('improved_gene_download.log')
    ]
)

logger = logging.getLogger(__name__)


class ImprovedGeneDownloader:
    """改进的基因数据下载器"""

    def __init__(self, email: str, api_key: Optional[str] = None,
                 output_dir: str = "./data/ncbi_genes",
                 max_retries: int = 3,
                 timeout: int = 30,
                 request_delay: float = 1.0):
        self.email = email
        self.api_key = api_key
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 配置NCBI API
        Entrez.email = email
        if api_key:
            Entrez.api_key = api_key
        Entrez.timeout = timeout

        self.max_retries = max_retries
        self.timeout = timeout
        self.request_delay = request_delay

        # 进度文件
        self.progress_file = self.output_dir / "improved_download_progress.json"
        self.final_output_file = self.output_dir / "gene_triplets_improved.json"

        logger.info(f"改进版下载器初始化完成")
        logger.info(f"输出目录: {self.output_dir}")
        logger.info(f"最大重试: {max_retries}次, 超时: {timeout}秒")
        logger.info(f"请求延迟: {request_delay}秒")

    def _safe_api_call(self, func, *args, **kwargs):
        """安全的API调用，处理所有可能的异常"""
        last_exception = None
        for attempt in range(self.max_retries):
            try:
                # 检查是否需要退出
                if shutdown_flag:
                    logger.info("检测到退出信号，停止API调用")
                    raise KeyboardInterrupt("用户中断")

                result = func(*args, **kwargs)

                # 关闭连接
                if hasattr(result, 'close'):
                    try:
                        result.close()
                    except:
                        pass

                return result

            except (URLError, HTTPError, socket.timeout, socket.error) as e:
                last_exception = e
                wait_time = min(2.0 * (2 ** attempt), 30)  # 限制最大等待时间
                logger.warning(f"网络错误 (尝试 {attempt + 1}/{self.max_retries}): {e}")
                logger.info(f"等待 {wait_time:.1f} 秒后重试...")

                for _ in range(int(wait_time * 2)):  # 每0.5秒检查一次
                    if shutdown_flag:
                        logger.info("检测到退出信号，停止重试")
                        raise KeyboardInterrupt("用户中断")
                    time.sleep(0.5)

            except Exception as e:
                last_exception = e
                logger.error(f"API调用错误 (尝试 {attempt + 1}/{self.max_retries}): {e}")
                logger.debug(f"错误详情: {traceback.format_exc()}")

                if attempt < self.max_retries - 1:
                    wait_time = 5.0
                    logger.info(f"等待 {wait_time:.1f} 秒后重试...")
                    for _ in range(int(wait_time * 2)):
                        if shutdown_flag:
                            raise KeyboardInterrupt("用户中断")
                        time.sleep(0.5)

        raise last_exception

    def _load_progress(self) -> Dict:
        """加载下载进度"""
        if self.progress_file.exists():
            try:
                with open(self.progress_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"加载进度文件失败: {e}")
        return {
            "completed_gene_ids": [],
            "failed_gene_ids": [],
            "gene_triplets": [],
            "start_time": None,
            "last_update": None
        }

    def _save_progress(self, progress: Dict):
        """保存下载进度"""
        try:
            progress["last_update"] = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(self.progress_file, 'w', encoding='utf-8') as f:
                json.dump(progress, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"保存进度文件失败: {e}")

    def _save_final_output(self, gene_triplets: List[GeneTriplet]):
        """保存最终输出文件"""
        try:
            output_data = []
            for triplet in gene_triplets:
                output_data.append({
                    "dna_sequence": triplet.dna_sequence,
                    "prompt": triplet.prompt,
                    "target_description": triplet.target_description,
                    "gene_metadata": triplet.gene_metadata
                })

            # 保存为JSON文件
            with open(self.final_output_file, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)

            logger.info(f"✓ 最终数据已保存到: {self.final_output_file}")
            logger.info(f"✓ 总共 {len(gene_triplets)} 个基因数据")

            # 计算文件大小
            file_size_mb = self.final_output_file.stat().st_size / (1024 * 1024)
            logger.info(f"✓ 文件大小: {file_size_mb:.2f} MB")

        except Exception as e:
            logger.error(f"保存最终输出失败: {e}")
            raise

    def get_human_gene_ids(self, limit: Optional[int] = None) -> List[str]:
        """获取人类基因ID列表"""
        logger.info("获取人类基因ID列表...")

        def fetch_ids():
            handle = Entrez.esearch(
                db="gene",
                term="Homo sapiens[Organism]",
                retmax=limit or 60000
            )
            record = Entrez.read(handle)
            handle.close()
            return record["IdList"]

        try:
            gene_ids = self._safe_api_call(fetch_ids)
            logger.info(f"✓ 找到 {len(gene_ids)} 个人类基因ID")
            return gene_ids
        except Exception as e:
            logger.error(f"获取基因ID失败: {e}")
            return []

    def download_gene_summary(self, gene_ids: List[str]) -> Dict[str, Dict]:
        """下载基因摘要信息"""
        logger.info(f"开始下载 {len(gene_ids)} 个基因的摘要信息...")

        gene_summaries = {}
        failed_ids = []
        batch_size = 100  # 减小批次大小提高稳定性

        for i in tqdm(range(0, len(gene_ids), batch_size), desc="下载基因摘要"):
            if shutdown_flag:
                logger.info("检测到退出信号，停止下载摘要")
                break

            batch_ids = gene_ids[i:i+batch_size]

            def fetch_batch():
                handle = Entrez.esummary(db="gene", id=",".join(batch_ids))
                records = Entrez.read(handle)
                handle.close()
                return records

            try:
                records = self._safe_api_call(fetch_batch)

                # 处理返回的数据格式
                if "DocumentSummarySet" in records:
                    doc_summaries = records["DocumentSummarySet"]
                    if "DocumentSummary" in doc_summaries:
                        summary_list = doc_summaries["DocumentSummary"]
                        # 确保是列表格式
                        if not isinstance(summary_list, list):
                            summary_list = [summary_list]
                        for record in summary_list:
                            # 从attributes中获取uid，或者从记录本身获取Id
                            if hasattr(record, 'attributes') and 'uid' in record.attributes:
                                gene_id = str(record.attributes['uid'])
                            else:
                                gene_id = str(record.get("Id", record.get("uid", "")))
                            if gene_id:
                                # 转换为普通字典以便序列化
                                record_dict = dict(record) if hasattr(record, 'keys') else record
                                gene_summaries[gene_id] = record_dict
                    elif isinstance(doc_summaries, list):
                        for record in doc_summaries:
                            if hasattr(record, 'attributes') and 'uid' in record.attributes:
                                gene_id = str(record.attributes['uid'])
                            else:
                                gene_id = str(record.get("Id", record.get("uid", "")))
                            if gene_id:
                                record_dict = dict(record) if hasattr(record, 'keys') else record
                                gene_summaries[gene_id] = record_dict
                elif isinstance(records, list):
                    for record in records:
                        if hasattr(record, 'attributes') and 'uid' in record.attributes:
                            gene_id = str(record.attributes['uid'])
                        else:
                            gene_id = str(record.get("Id", record.get("uid", "")))
                        if gene_id:
                            record_dict = dict(record) if hasattr(record, 'keys') else record
                            gene_summaries[gene_id] = record_dict

                time.sleep(self.request_delay)

            except Exception as e:
                logger.error(f"下载批次 {i//batch_size + 1} 最终失败: {e}")
                failed_ids.extend(batch_ids)

        if failed_ids:
            logger.warning(f"下载失败的基因ID: {len(failed_ids)}")

        logger.info(f"✓ 成功下载 {len(gene_summaries)} 个基因摘要")
        return gene_summaries, failed_ids

    def download_gene_sequence(self, gene_id: str, gene_summary: Dict) -> Optional[str]:
        """下载单个基因序列"""
        def fetch_gene_xml():
            handle = Entrez.efetch(db="gene", id=gene_id, retmode="xml")
            gene_xml = handle.read()
            handle.close()
            return gene_xml

        def fetch_sequence(accession):
            seq_handle = Entrez.efetch(
                db="nucleotide",
                id=accession,
                rettype="fasta",
                retmode="text"
            )
            fasta_data = seq_handle.read()
            seq_handle.close()
            return fasta_data

        try:
            if shutdown_flag:
                logger.info(f"检测到退出信号，跳过基因 {gene_id}")
                return None

            # 获取基因组信息
            gene_xml = self._safe_api_call(fetch_gene_xml)

            # 解析XML获取genomic accession
            accession = self._extract_genomic_accession(gene_xml)
            if not accession:
                logger.warning(f"基因 {gene_id} 找不到genomic accession")
                return None

            logger.debug(f"基因 {gene_id} 使用 accession: {accession}")

            # 下载序列
            fasta_data = self._safe_api_call(fetch_sequence, accession)

            # 解析FASTA
            from io import StringIO
            from Bio import SeqIO
            seq_record = SeqIO.read(StringIO(fasta_data), "fasta")
            return str(seq_record.seq)

        except Exception as e:
            logger.error(f"下载基因 {gene_id} 序列失败: {e}")
            return None

    def _extract_genomic_accession(self, gene_xml: str) -> Optional[str]:
        """从基因XML中提取genomic accession"""
        try:
            import xml.etree.ElementTree as ET

            # 确保gene_xml是字符串
            if isinstance(gene_xml, bytes):
                gene_xml = gene_xml.decode('utf-8')

            root = ET.fromstring(gene_xml)

            # 收集所有accession
            accessions = []
            for elem in root.iter():
                if elem.tag == "Gene-commentary_accession" and elem.text:
                    accession = elem.text.strip()
                    accessions.append(accession)

            if not accessions:
                logger.debug("没有找到任何accession")
                return None

            logger.debug(f"找到 {len(accessions)} 个accession: {accessions[:10]}...")

            # 首先尝试查找 NC_ 开头的 genomic accession (染色体参考序列)
            for accession in accessions:
                if accession.startswith("NC_"):
                    logger.debug(f"选择NC_开头的accession: {accession}")
                    return accession

            # 如果没找到NC_开头的，尝试查找其他可能的genomic accession
            for accession in accessions:
                if (accession.startswith(("NG_", "NT_", "NW_", "AC_", "CM_", "CP_")) or
                    accession.startswith(("AC", "NG", "NT", "NW", "CM", "CP"))):
                    logger.debug(f"选择genomic accession: {accession}")
                    return accession

            # 如果还是没找到，尝试查找任何序列accession（包括NM_的mRNA序列作为备选）
            for accession in accessions:
                if len(accession) >= 3 and '_' in accession:
                    logger.debug(f"选择备选accession: {accession}")
                    return accession

            logger.debug(f"没有找到合适的accession，所有accession: {accessions}")
            return None
        except Exception as e:
            logger.error(f"解析XML失败: {e}")
            import traceback
            logger.debug(f"XML解析错误详情: {traceback.format_exc()}")
            return None

    def process_gene(self, gene_id: str, gene_summary: Dict,
                    processor: NCBIGeneProcessor) -> Optional[GeneTriplet]:
        """处理单个基因，生成三胞胎数据"""
        try:
            if shutdown_flag:
                return None

            # 下载序列
            gene_sequence = self.download_gene_sequence(gene_id, gene_summary)
            if not gene_sequence:
                return None

            # 处理基因记录
            gene_record = processor.process_single_gene(
                gene_id, gene_summary, gene_sequence
            )

            if gene_record is None:
                return None

            # 创建三胞胎数据
            triplet = processor.create_gene_triplet(gene_record)
            return triplet

        except Exception as e:
            logger.error(f"处理基因 {gene_id} 失败: {e}")
            return None

    def download_all_genes(self, limit: Optional[int] = None):
        """下载所有基因数据"""
        logger.info("=" * 60)
        logger.info("开始下载基因数据集（改进版）")
        logger.info("=" * 60)

        start_time = time.time()

        # 加载进度
        progress = self._load_progress()
        if not progress.get("start_time"):
            progress["start_time"] = time.strftime("%Y-%m-%d %H:%M:%S")

        completed_ids = set(progress.get("completed_gene_ids", []))
        failed_ids = set(progress.get("failed_gene_ids", []))
        existing_triplets = progress.get("gene_triplets", [])

        logger.info(f"已完成的基因: {len(completed_ids)}")
        logger.info(f"失败的基因: {len(failed_ids)}")

        # 获取所有基因ID
        all_gene_ids = self.get_human_gene_ids(limit)
        if not all_gene_ids:
            logger.error("无法获取基因ID列表")
            return

        # 过滤需要下载的基因
        remaining_ids = [gid for gid in all_gene_ids
                         if gid not in completed_ids and gid not in failed_ids]

        if not remaining_ids:
            logger.info("所有基因已下载完成！")
            # 加载已有数据
            gene_triplets = [GeneTriplet(**t) for t in existing_triplets]
        else:
            logger.info(f"需要下载: {len(remaining_ids)} 个基因")

            # 创建处理器
            config = NCBIConfig(
                email=self.email,
                api_key=self.api_key,
                max_retries=1,  # 在外层已经处理重试
                request_delay=0
            )
            processor = NCBIGeneProcessor(config)

            # 下载摘要（批量）
            logger.info("步骤1: 下载基因摘要...")
            gene_summaries, summary_failed = self.download_gene_summary(remaining_ids)
            failed_ids.update(summary_failed)

            # 下载序列并处理（逐个，因为需要序列）
            logger.info("步骤2: 下载基因序列并处理...")
            gene_triplets = [GeneTriplet(**t) for t in existing_triplets]

            for gene_id in tqdm(remaining_ids, desc="处理基因"):
                if shutdown_flag:
                    logger.info("检测到退出信号，停止处理基因")
                    break

                if gene_id not in gene_summaries:
                    failed_ids.add(gene_id)
                    continue

                triplet = self.process_gene(gene_id, gene_summaries[gene_id], processor)

                if triplet:
                    gene_triplets.append(triplet)
                    completed_ids.add(gene_id)
                else:
                    failed_ids.add(gene_id)

                # 定期保存进度
                if len(gene_triplets) % 50 == 0:  # 更频繁保存
                    progress = {
                        "completed_gene_ids": list(completed_ids),
                        "failed_gene_ids": list(failed_ids),
                        "gene_triplets": [self._triplet_to_dict(t) for t in gene_triplets],
                        "start_time": progress.get("start_time"),
                        "last_update": time.strftime("%Y-%m-%d %H:%M:%S")
                    }
                    self._save_progress(progress)
                    logger.info(f"进度保存: {len(gene_triplets)}/{len(all_gene_ids)}")

                time.sleep(self.request_delay)

        # 保存最终输出
        if not shutdown_flag:
            logger.info("步骤3: 保存最终数据文件...")
            self._save_final_output(gene_triplets)

            # 清理进度文件
            if self.progress_file.exists():
                try:
                    self.progress_file.unlink()
                    logger.info("✓ 已清理进度文件")
                except:
                    pass
        else:
            # 保存当前进度
            progress = {
                "completed_gene_ids": list(completed_ids),
                "failed_gene_ids": list(failed_ids),
                "gene_triplets": [self._triplet_to_dict(t) for t in gene_triplets],
                "start_time": progress.get("start_time"),
                "last_update": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            self._save_progress(progress)
            logger.info("进度已保存，可以稍后继续")

        # 数据验证和统计
        if not shutdown_flag:
            self._validate_and_statistics(gene_triplets)

        end_time = time.time()
        elapsed_hours = (end_time - start_time) / 3600

        logger.info("=" * 60)
        if shutdown_flag:
            logger.info("✓ 下载已中断（进度已保存）")
        else:
            logger.info("✓ 下载完成！")
        logger.info(f"✓ 成功: {len(gene_triplets)} 个基因")
        logger.info(f"✓ 失败: {len(failed_ids)} 个基因")
        logger.info(f"✓ 用时: {elapsed_hours:.1f} 小时")
        logger.info(f"✓ 输出文件: {self.final_output_file}")
        logger.info("=" * 60)

    def _validate_and_statistics(self, gene_triplets: List[GeneTriplet]):
        """验证数据并生成统计信息"""
        logger.info("=" * 60)
        logger.info("数据验证和统计")
        logger.info("=" * 60)

        if not gene_triplets:
            logger.warning("没有数据可验证")
            return

        # 统计信息
        sequence_lengths = []
        description_lengths = []
        valid_count = 0
        invalid_count = 0

        for triplet in gene_triplets:
            # 验证必需字段
            if not triplet.dna_sequence or not triplet.prompt or not triplet.target_description:
                invalid_count += 1
                continue

            # 验证DNA序列格式
            valid_bases = set('ACGTN')
            if not all(base.upper() in valid_bases for base in triplet.dna_sequence):
                invalid_count += 1
                continue

            valid_count += 1
            sequence_lengths.append(len(triplet.dna_sequence))
            description_lengths.append(len(triplet.target_description))

        # 输出统计
        logger.info(f"✓ 有效数据: {valid_count}/{len(gene_triplets)}")
        if invalid_count > 0:
            logger.warning(f"⚠ 无效数据: {invalid_count}")

        if sequence_lengths:
            logger.info(f"✓ 序列长度统计:")
            logger.info(f"  - 最小: {min(sequence_lengths):,} bp")
            logger.info(f"  - 最大: {max(sequence_lengths):,} bp")
            logger.info(f"  - 平均: {sum(sequence_lengths)/len(sequence_lengths):,.0f} bp")
            logger.info(f"  - 中位数: {sorted(sequence_lengths)[len(sequence_lengths)//2]:,} bp")

        if description_lengths:
            logger.info(f"✓ 描述长度统计:")
            logger.info(f"  - 最小: {min(description_lengths)} 字符")
            logger.info(f"  - 最大: {max(description_lengths)} 字符")
            logger.info(f"  - 平均: {sum(description_lengths)/len(description_lengths):.0f} 字符")

        # 保存统计信息
        stats_file = self.output_dir / "improved_dataset_statistics.json"
        stats = {
            "total_genes": len(gene_triplets),
            "valid_genes": valid_count,
            "invalid_genes": invalid_count,
            "sequence_length_stats": {
                "min": min(sequence_lengths) if sequence_lengths else 0,
                "max": max(sequence_lengths) if sequence_lengths else 0,
                "mean": sum(sequence_lengths)/len(sequence_lengths) if sequence_lengths else 0,
                "median": sorted(sequence_lengths)[len(sequence_lengths)//2] if sequence_lengths else 0
            },
            "description_length_stats": {
                "min": min(description_lengths) if description_lengths else 0,
                "max": max(description_lengths) if description_lengths else 0,
                "mean": sum(description_lengths)/len(description_lengths) if description_lengths else 0
            }
        }

        try:
            with open(stats_file, 'w', encoding='utf-8') as f:
                json.dump(stats, f, indent=2, ensure_ascii=False)
            logger.info(f"✓ 统计信息已保存到: {stats_file}")
        except Exception as e:
            logger.warning(f"保存统计信息失败: {e}")

    def _triplet_to_dict(self, triplet: GeneTriplet) -> Dict:
        """将GeneTriplet转换为字典"""
        return {
            "dna_sequence": triplet.dna_sequence,
            "prompt": triplet.prompt,
            "target_description": triplet.target_description,
            "gene_metadata": triplet.gene_metadata
        }


def main():
    parser = argparse.ArgumentParser(description="改进的基因数据下载脚本")
    parser.add_argument(
        "--email",
        type=str,
        required=True,
        help="NCBI API邮箱（必需）"
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="NCBI API密钥（可选，可提高请求限制）"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="要下载的基因数量（默认: 1000，建议先测试）"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/ncbi_genes",
        help="输出目录（默认: ./data/ncbi_genes）"
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=3,
        help="最大重试次数（默认: 3）"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="请求超时时间（秒，默认: 30）"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="请求间隔时间（秒，默认: 1.0）"
    )

    args = parser.parse_args()

    # 创建下载器
    downloader = ImprovedGeneDownloader(
        email=args.email,
        api_key=args.api_key,
        output_dir=args.output_dir,
        max_retries=args.max_retries,
        timeout=args.timeout,
        request_delay=args.delay
    )

    # 开始下载
    try:
        downloader.download_all_genes(limit=args.limit)
    except KeyboardInterrupt:
        logger.info("\n用户中断下载，进度已保存")
        logger.info(f"可以重新运行脚本继续下载")
    except Exception as e:
        logger.error(f"下载过程中出错: {e}")
        logger.debug(f"错误详情: {traceback.format_exc()}")
        raise


if __name__ == "__main__":
    main()