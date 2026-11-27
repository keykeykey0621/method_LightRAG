# method_LightRAG

`method_LightRAG` 是采用改进文本分块的 LightRAG 检索项目。它将已有 CSV 图谱与文档文本索引解耦：保留实体、关系及其向量，只重建新文本块、BGE-M3 文本块向量、文本块索引、元数据和来源映射。

本项目可独立运行，不依赖同级目录中的 `method_LightRAG_base`。代码、测试集和配置均使用项目相对路径；模型缓存和正式索引由本项目自己的 `models/`、`storage/` 提供。

## 最小目录

```text
method_LightRAG/
├─ app/                    # 检索接口
├─ data/testset/           # 4 个全量测试集，共 304 题
├─ models/                 # 独立 BGE-M3 缓存（由 Hugging Face 分发）
├─ storage/                # 正式索引（由 Hugging Face 分发）
├─ results/recall_eval/    # 全量评测汇总及报告
├─ evaluate_full.py        # 唯一的全量评测入口
├─ .env.example
└─ requirements.txt
```

## 项目分发与大文件获取

项目采用两个仓库分工保存：

- [GitHub 仓库](https://github.com/keykeykey0621/method_LightRAG)：保存代码、配置示例、测试集、评测脚本和评测汇总结果。
- [Hugging Face 仓库](https://huggingface.co/keykeykey0621/method_LightRAG)：保存完整的 `models/` 和 `storage/`。

`models/` 和 `storage/` 体积较大，已由 GitHub 仓库的 `.gitignore` 排除。完整运行环境必须同时具备 GitHub 中的代码和 Hugging Face 中的这两个目录。项目不应从 `method_LightRAG_base` 建立软链接或读取缓存。

### 1. 获取代码

```bash
git clone https://github.com/keykeykey0621/method_LightRAG.git
cd method_LightRAG
```

### 2. 安装依赖

```bash
python -m pip install -r requirements.txt
```

安装完成后应能执行 `hf --help`。如果 Hugging Face 仓库为私有仓库，还需要使用具有读取权限的 Access Token 登录：

```bash
hf auth login
```

公开仓库不需要登录。

### 3. 下载模型和正式索引

必须在 GitHub 项目根目录中执行以下命令：

```bash
hf download keykeykey0621/method_LightRAG \
  models/ storage/ \
  --local-dir .
```

该命令只从 Hugging Face 下载 `models/` 和 `storage/`，不会覆盖 GitHub 中的代码、README、测试集或评测结果。`--local-dir .` 表示保持 Hugging Face 仓库中的相对目录结构，将文件直接放入当前项目：

```text
method_LightRAG/
├─ models/
│  └─ huggingface/         # BGE-M3 模型及缓存文件
└─ storage/                # LightRAG 图谱、KV 和向量索引
```

下载支持断点续传。下载中断后，在同一目录重新执行相同命令即可；已完成且未变化的文件不会重复下载。

如本机的 `hf` 命令不可用，也可以使用 Python 下载：

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='keykeykey0621/method_LightRAG', local_dir='.', allow_patterns=['models/**', 'storage/**'])"
```

不要在项目目录中对 Hugging Face 仓库执行 `git clone`，否则会引入第二个 Git 仓库。应使用上述 `hf download` 或 `snapshot_download`。

### 4. 检查下载结果

下载完成后，至少应存在以下文件：

```text
models/huggingface/models--BAAI--bge-m3/
storage/config_storage_anchor.json
storage/graph_chunk_entity_relation.graphml
storage/kv_store_entity_chunks.json
storage/kv_store_relation_chunks.json
storage/kv_store_text_chunks.json
storage/kv_workspace_config.json
storage/vdb_chunks.json
storage/vdb_entities.json
storage/vdb_relationships.json
```

服务器上 `models/` 通过硬链接和软链接复用模型权重，物理占用约为 4.3 GB；Hugging Face 下载到普通文件系统后会展开这些链接，`models/` 的逻辑文件量约为 13.7 GB。`storage/` 约为 11.3 GB，因此完整下载量约为 25.0 GB，建议至少预留 30 GB 可用空间。缺少任何 `vdb_*.json` 或 `kv_store_*.json` 都可能导致索引不完整，不应只下载部分文件。

### 5. 配置本地路径

复制配置示例：

```bash
cp .env.example .env
```

确认 `.env` 中使用项目相对路径：

```dotenv
LIGHTRAG_STORAGE_DIR=./storage
EMBEDDING_MODEL_CACHE=./models/huggingface
EMBEDDING_MODEL=BAAI/bge-m3
```

模型和索引完整下载后，可启用离线模式，避免运行时再次访问 Hugging Face：

```dotenv
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
```

## 安装与配置

项目不要求创建或激活 `.venv`。在 Python 3.10 或 3.11 环境中进入项目根目录，直接安装依赖：

```bash
python -m pip install -r requirements.txt
cp .env.example .env
```

把 API Key 写入环境变量 `OPENAI_API_KEY`，或放在项目根目录的 `API_key.txt`。如需离线运行 BGE-M3，请先把完整模型缓存放到 `models/huggingface/`，并在 `.env` 中设置：

```bash
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
```

## 启动检索接口

从项目根目录加载 `.env` 后运行：

```bash
uvicorn app.api:app --host 0.0.0.0 --port 18080
```

健康检查：

```bash
curl http://127.0.0.1:18080/health
```

检索请求：

```bash
curl -X POST http://127.0.0.1:18080/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"示例检索问题","mode":"mix","generate_answer":false}'
```

接口响应保留 `context`、`key_nodes`、`nodes`、`edges`、`chunks`、`kg_id`、`trace_id` 和耗时字段。`generate_answer=true` 时还必须提供 `llm_config`。

## 全量评测

项目只保留一个评测脚本。默认使用 `data/testset/` 的 304 个 query，生成 Top-10 召回、关键词召回率@5/@10、大模型证据级匹配判断和 Markdown 报告：

```bash
python evaluate_full.py
```

可按阶段断点运行：

```bash
python evaluate_full.py --stages retrieval keyword
python evaluate_full.py --stages judge report
python evaluate_full.py --stages report
```

也可使用通用路径覆盖默认位置：

```bash
python evaluate_full.py \
  --testset-dir /path/to/testset \
  --output-dir /path/to/results
```

已有汇总结果保存在 `results/recall_eval/`。逐题 JSONL 会在重新评测时生成，但默认不提交 Git。
