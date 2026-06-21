#!/usr/bin/env python3
"""
探索基因XML结构的脚本
"""

from Bio import Entrez
import xml.etree.ElementTree as ET
import json

# 设置邮箱
Entrez.email = 'test@example.com'

def explore_gene_structure(gene_id):
    """探索单个基因的完整XML结构"""
    try:
        handle = Entrez.efetch(db='gene', id=gene_id, retmode='xml')
        xml_data = handle.read()
        handle.close()

        if isinstance(xml_data, bytes):
            xml_data = xml_data.decode('utf-8')

        print(f"\n基因 {gene_id} XML结构分析:")
        print("="*60)

        root = ET.fromstring(xml_data)

        # 递归函数来打印XML树结构
        def print_tree(element, indent=0):
            indent_str = "  " * indent
            text = element.text.strip() if element.text and element.text.strip() else ""
            attrs = ""
            if element.attrib:
                attrs = f" (attrs: {element.attrib})"
            print(f"{indent_str}{element.tag}{attrs} {text}")

            for child in element:
                print_tree(child, indent + 1)

        # 只打印前几层，避免输出过长
        def print_tree_limited(element, max_depth=3, current_depth=0):
            indent_str = "  " * current_depth
            text = element.text.strip() if element.text and element.text.strip() else ""

            if current_depth < max_depth:
                attrs = ""
                if element.attrib:
                    attrs = f" (attrs: {element.attrib})"
                print(f"{indent_str}{element.tag}{attrs} {text}")

                for child in element:
                    print_tree_limited(child, max_depth, current_depth + 1)
            else:
                print(f"{indent_str}{element.tag} ... (子元素省略)")

        # 搜索包含"accession"的元素
        def find_accession_elements(element, path=""):
            results = []
            current_path = f"{path}/{element.tag}" if path else element.tag

            if 'accession' in element.tag.lower():
                text = element.text.strip() if element.text else ""
                results.append((current_path, text))

            if element.attrib and any('accession' in k.lower() for k in element.attrib):
                for k, v in element.attrib.items():
                    if 'accession' in k.lower():
                        results.append((f"{current_path}@{k}", v))

            for child in element:
                results.extend(find_accession_elements(child, current_path))

            return results

        # 搜索包含"sequence"的元素
        def find_sequence_elements(element, path=""):
            results = []
            current_path = f"{path}/{element.tag}" if path else element.tag

            if 'seq' in element.tag.lower() or 'sequence' in element.tag.lower():
                text = element.text.strip() if element.text and element.text.strip() else ""
                if len(text) < 100:  # 只显示短的文本
                    results.append((current_path, text))
                else:
                    results.append((current_path, f"[长度: {len(text)}]"))

            for child in element:
                results.extend(find_sequence_elements(child, current_path))

            return results

        print("1. 基本结构（前3层）:")
        print_tree_limited(root, max_depth=3)

        print("\n2. 包含'accession'的元素:")
        accession_elements = find_accession_elements(root)
        for path, text in accession_elements:
            print(f"  {path}: {text}")

        print("\n3. 包含'seq'的元素:")
        sequence_elements = find_sequence_elements(root)
        for path, text in sequence_elements:
            print(f"  {path}: {text}")

        # 查找基因名称和描述
        print("\n4. 基因基本信息:")
        gene_name = root.find('.//Gene-ref/Gene-ref_locus')
        if gene_name is not None and gene_name.text:
            print(f"  基因名称: {gene_name.text}")

        gene_desc = root.find('.//Gene-ref/Gene-ref_desc')
        if gene_desc is not None and gene_desc.text:
            print(f"  基因描述: {gene_desc.text}")

    except Exception as e:
        print(f"处理基因 {gene_id} 失败: {e}")

if __name__ == "__main__":
    # 测试一个基因ID
    gene_id = "1"  # 使用一个简单的基因ID
    explore_gene_structure(gene_id)