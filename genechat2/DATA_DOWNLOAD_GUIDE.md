# 基因数据下载指南

本指南说明如何预先下载基因数据到本地文件，然后上传到服务器进行训练。

## 📋 概述

根据论文要求，需要下载 **50,248** 个人类基因的数据。由于下载过程可能较长且容易中断，我们提供了专门的下载脚本，支持：

- ✅ **断点续传**：中断后可以继续下载
- ✅ **自动重试**：网络错误时自动重试（最多5次）
- ✅ **进度保存**：实时保存下载进度
- ✅ **数据验证**：自动验证数据完整性

## 🚀 快速开始

### 1. 准备环境

确保已安装所需依赖：

```bash
pip install biopython tqdm
```

### 2. 下载数据

运行下载脚本（需要NCBI API邮箱）：

```bash
python scripts/download_gene_data.py \
    --email your_email@example.com \
    --limit 50248 \
    --output_dir ./data/ncbi_genes
```

**参数说明：**
- `--email`: NCBI API邮箱（必需，用于API请求）
- `--api_key`: NCBI API密钥（可选，可提高请求限制）
- `--limit`: 要下载的基因数量（默认: 50248，论文中的数量）
- `--output_dir`: 输出目录（默认: `./data/ncbi_genes`）
- `--max_retries`: 最大重试次数（默认: 5）
- `--timeout`: 请求超时时间，秒（默认: 60）

### 3. 下载过程

脚本会：
1. 获取所有人类基因ID
2. 批量下载基因摘要信息
3. 逐个下载基因序列并处理
4. 生成三胞胎格式数据（DNA序列、提示、目标描述）
5. 保存为JSON文件

**预计时间：**
- 下载50,248个基因可能需要数小时到数天（取决于网络和API限制）
- 建议使用NCBI API密钥以提高请求限制

### 4. 输出文件

下载完成后，会在输出目录生成：

- `gene_triplets_complete.json`: 完整的基因数据文件（**这是要上传到服务器的文件**）
- `dataset_statistics.json`: 数据集统计信息
- `gene_download.log`: 下载日志

### 5. 上传到服务器

将 `gene_triplets_complete.json` 文件上传到服务器的 `data/ncbi_genes/` 目录：

```bash
# 在服务器上
mkdir -p data/ncbi_genes

# 上传文件（使用scp或其他工具）
scp gene_triplets_complete.json user@server:/path/to/genechat2/data/ncbi_genes/
```

## 📁 文件结构

下载后的目录结构：

```
data/ncbi_genes/
├── gene_triplets_complete.json    # 完整数据文件（主要文件）
├── dataset_statistics.json        # 统计信息
├── download_progress.json         # 下载进度（下载完成后会自动删除）
└── gene_dataset_*.json            # 其他格式的数据文件（如果有）
```

## 🔄 断点续传

如果下载中断，只需重新运行相同的命令，脚本会自动：

1. 检测已下载的基因
2. 跳过已完成的基因
3. 继续下载剩余的基因

进度保存在 `download_progress.json` 文件中。

## 📊 数据格式

输出的JSON文件格式：

```json
[
  {
    "dna_sequence": "ATCGATCG...",
    "prompt": "please predict the function of this gene",
    "target_description": "This gene belongs to Homo sapiens...",
    "gene_metadata": {
      "gene_id": "1",
      "gene_symbol": "A1BG",
      "organism": "Homo sapiens",
      "sequence_length": 50000,
      ...
    }
  },
  ...
]
```

## ✅ 验证数据

训练脚本会自动检测并使用本地数据文件：

```python
# dataset_builder.py 会按以下顺序查找数据：
# 1. data/ncbi_genes/gene_triplets_complete.json (优先)
# 2. cache/gene_triplets.json (缓存)
# 3. 在线下载（不推荐）
```

如果文件存在，训练时会自动加载，无需在线下载。

## ⚠️ 注意事项

1. **NCBI API限制**：
   - 无API密钥：每秒最多3次请求
   - 有API密钥：每秒最多10次请求
   - 建议申请API密钥以加快下载速度

2. **网络稳定性**：
   - 下载过程较长，建议在稳定的网络环境下运行
   - 如果经常中断，可以分多次运行（脚本支持断点续传）

3. **存储空间**：
   - 50,248个基因的数据文件可能很大（数GB）
   - 确保有足够的磁盘空间

4. **API邮箱**：
   - NCBI要求提供有效的邮箱地址
   - 建议使用真实邮箱，避免被限制

## 🐛 故障排除

### 问题1：下载很慢或经常中断

**解决方案：**
- 使用 `--api_key` 参数提供NCBI API密钥
- 增加 `--timeout` 值（如120秒）
- 使用稳定的网络连接

### 问题2：某些基因下载失败

**解决方案：**
- 这是正常的，某些基因可能没有序列数据
- 脚本会记录失败的基因ID
- 可以稍后重试失败的基因

### 问题3：内存不足

**解决方案：**
- 脚本会定期保存进度，不会占用太多内存
- 如果仍然有问题，可以减少 `--limit` 值分批下载

## 📝 示例命令

### 完整下载（推荐）

```bash
python scripts/download_gene_data.py \
    --email your_email@example.com \
    --api_key your_api_key \
    --limit 50248 \
    --output_dir ./data/ncbi_genes \
    --max_retries 5 \
    --timeout 60
```

### 测试下载（少量数据）

```bash
python scripts/download_gene_data.py \
    --email your_email@example.com \
    --limit 100 \
    --output_dir ./data/ncbi_genes
```

### 继续中断的下载

```bash
# 只需重新运行相同命令即可
python scripts/download_gene_data.py \
    --email your_email@example.com \
    --limit 50248 \
    --output_dir ./data/ncbi_genes
```

## 🔗 相关资源

- [NCBI Entrez API文档](https://www.ncbi.nlm.nih.gov/books/NBK25497/)
- [申请NCBI API密钥](https://www.ncbi.nlm.nih.gov/account/settings/)
- 项目配置文件：`configs/genechat_config.yaml`

## 📞 获取帮助

如果遇到问题，请检查：
1. `gene_download.log` 日志文件
2. 网络连接是否正常
3. NCBI API是否可访问

---

**提示**：下载完成后，记得将 `gene_triplets_complete.json` 文件上传到服务器，这样训练时就不需要在线下载了！


