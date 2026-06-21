#!/usr/bin/env python3
"""
调试特定基因的XML结构
"""

from Bio import Entrez
import xml.etree.ElementTree as ET

# 设置邮箱
Entrez.email = 'test@example.com'

def debug_gene_accession(gene_id):
    """深入调试单个基因的accession提取"""
    try:
        print(f"\n调试基因 {gene_id}:")
        print("="*50)

        # 获取基因XML
        handle = Entrez.efetch(db='gene', id=gene_id, retmode='xml')
        xml_data = handle.read()
        handle.close()

        if isinstance(xml_data, bytes):
            xml_data = xml_data.decode('utf-8')

        print(f"XML长度: {len(xml_data)}")

        # 解析XML
        root = ET.fromstring(xml_data)

        # 查找所有Gene-commentary_accession
        print("\n所有Gene-commentary_accession元素:")
        accessions = []
        for elem in root.iter():
            if elem.tag == "Gene-commentary_accession" and elem.text:
                accession = elem.text.strip()
                accessions.append(accession)
                parent = elem.parent if hasattr(elem, 'parent') else "unknown"

                # 查看上下文
                context = []
                current = elem
                while current is not None and len(context) < 5:
                    context.insert(0, current.tag)
                    if hasattr(current, 'parent'):
                        current = current.parent
                    else:
                        break

                print(f"  {accession} (路径: {' -> '.join(context[-3:])})")

        # 查找Gene-commentary_type以了解上下文
        print("\n相关Gene-commentary_type:")
        for elem in root.iter():
            if elem.tag == "Gene-commentary_type" and elem.text:
                print(f"  {elem.text}")

                # 查找相邻的accession
                for sibling in elem.itersiblings():
                    if sibling.tag == "Gene-commentary_accession" and sibling.text:
                        print(f"    -> 对应的accession: {sibling.text}")
                        break

        # 尝试找到基因的基本信息
        print("\n基因基本信息:")
        gene_name = root.find('.//Gene-ref/Gene-ref_locus')
        if gene_name is not None and gene_name.text:
            print(f"  基因名称: {gene_name.text}")

        gene_desc = root.find('.//Gene-ref/Gene-ref_desc')
        if gene_desc is not None and gene_desc.text:
            print(f"  基因描述: {gene_desc.text}")

        # 尝试分析为什么找不到合适的accession
        print("\n分析:")
        nc_accessions = [a for a in accessions if a.startswith("NC_")]
        if nc_accessions:
            print(f"  ✓ 找到 {len(nc_accessions)} 个NC_开头的accession: {nc_accessions}")
        else:
            print(f"  ✗ 没有找到NC_开头的accession")
            print(f"  所有accession类型:")
            types = {}
            for a in accessions:
                prefix = a.split('_')[0] if '_' in a else 'no_underscore'
                types[prefix] = types.get(prefix, 0) + 1
            for prefix, count in types.items():
                print(f"    {prefix}: {count}")

        return accessions

    except Exception as e:
        print(f"调试失败: {e}")
        import traceback
        traceback.print_exc()
        return []

if __name__ == "__main__":
    # 测试几个基因ID
    gene_ids = ["144432490", "1", "2", "1000"]  # 混合测试失败的基因和可能成功的基因

    for gene_id in gene_ids:
        accessions = debug_gene_accession(gene_id)
        print(f"\n总结: 基因 {gene_id} 有 {len(accessions)} 个accession")