#!/usr/bin/env python3
"""
调试基因XML结构的脚本
"""

from Bio import Entrez
import xml.etree.ElementTree as ET

# 设置邮箱（请替换为你的邮箱）
Entrez.email = 'test@example.com'

def test_gene_xml(gene_id):
    """测试单个基因的XML结构"""
    try:
        handle = Entrez.efetch(db='gene', id=gene_id, retmode='xml')
        xml_data = handle.read()
        handle.close()

        # 确保xml_data是字符串
        if isinstance(xml_data, bytes):
            xml_data = xml_data.decode('utf-8')

        print(f"基因 {gene_id} XML分析:")
        print(f"XML长度: {len(xml_data)}")

        # 检查关键字段
        print(f"包含 GenomicInfoType: {'GenomicInfoType' in xml_data}")
        print(f"包含 ChrAccVer: {'ChrAccVer' in xml_data}")
        print(f"包含 accession: {'accession' in xml_data}")

        # 尝试解析XML
        try:
            root = ET.fromstring(xml_data)

            # 查找所有GenomicInfoType元素
            genomic_infos = root.findall('.//GenomicInfoType')
            print(f"找到 {len(genomic_infos)} 个GenomicInfoType元素")

            for i, genomic_info in enumerate(genomic_infos):
                print(f"\nGenomicInfoType #{i+1}:")
                for child in genomic_info:
                    print(f"  {child.tag}: {child.text}")
                    if child.tag == 'ChrAccVer' and child.text:
                        print(f"  *** 找到genomic accession: {child.text} ***")
                        return child.text

            # 如果没找到ChrAccVer，看看有什么
            print("\n所有顶级元素:")
            for child in root:
                print(f"  {child.tag}")

        except ET.ParseError as e:
            print(f"XML解析错误: {e}")

        return None

    except Exception as e:
        print(f"获取基因 {gene_id} 失败: {e}")
        return None

if __name__ == "__main__":
    # 测试几个基因ID
    test_ids = ["144432490", "144432488", "1", "2", "3"]

    for gene_id in test_ids:
        print("="*60)
        accession = test_gene_xml(gene_id)
        if accession:
            print(f"✓ 基因 {gene_id} 有genomic accession: {accession}")
        else:
            print(f"✗ 基因 {gene_id} 没有找到genomic accession")
        print()