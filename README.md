# 财报检索与问答系统（RAG）

上传财报 PDF，用自然语言提问，系统检索相关段落后生成回答，并列出引用的页码和原文片段。

## 功能

- **混合检索**：BM25 关键词检索和向量检索各取一批候选，用 RRF（Reciprocal Rank Fusion）按名次融合。
- **多轮追问**：先结合对话历史，把“那 2024 年呢？”这类追问改写成完整问题，再去检索。
- **引用溯源**：回答附页码，页面上可以展开查看检索到的原文和分数。
- **评测**：基于 3 份上市公司年报的 50 题评测集，以及对比脚本。

## 流程

```mermaid
flowchart LR
    A[PDF] --> B[PyMuPDF 按页解析] --> C[切片]
    C --> D[(Chroma 向量库)]
    C --> E[BM25 索引]
    Q[提问 + 对话历史] --> R[改写追问]
    R --> D
    R --> E
    D --> F[RRF 融合，取前 5 段]
    E --> F
    F --> G[大模型生成回答和引用]
```

## 技术栈

Python 3.12、FastAPI、Streamlit、Chroma、PyMuPDF、OpenAI API（`text-embedding-3-small`、`gpt-4o-mini`）。BM25 为自行实现，支持中英文。

## 快速开始

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

在 `.env` 里填入自己的 `OPENAI_API_KEY`，然后启动后端：

```bash
.venv/bin/python -m uvicorn backend.main:app --port 8000
```

另开一个终端，启动网页：

```bash
.venv/bin/python -m streamlit run frontend/streamlit_app.py
```

上传 PDF 和提问时，文档内容会发送给 OpenAI，并产生费用。

### 接口

| 接口 | 作用 |
|---|---|
| `GET /health` | 健康检查 |
| `GET /documents` | 列出已建立索引的文档 |
| `POST /documents` | 上传 PDF 并建立索引 |
| `POST /ask` | 提问，返回回答、引用片段和改写后的问题 |

启动后端后，可在 `http://localhost:8000/docs` 查看接口文档。

## 评测结果

50 题分为 20 道调参题和 30 道测试题，测试题只在最后跑一次。

| 指标（30 道测试题） | 最初版 | 当前版 | 差值的 95% 区间 |
|---|---|---|---|
| Recall@5 | 61.5% | **85.6%** | +9.3 ~ +40.7 个百分点 |
| 答案得分 | 62.2% | **84.7%** | +9.2 ~ +38.3 个百分点 |
| 完全答对 | 18/30 | **25/30** | — |

主要改动有两处：

1. **融合方式**：最初版把两路分数直接加权，只被一路找到的片段在另一路记 0 分，BM25 第 1 名也可能被挤出前 10。改用 RRF 后只比较名次。
2. **追问改写**：最初版直接用追问原文检索，缺少公司、指标等信息。

说明：

- Recall@5 只统计有标注证据的 27 题，另外 3 题考察文档中没有答案时能否拒答。
- 评测脚本、题目、标准答案和逐条复核借助 AI 编程工具（Claude Code）完成，复核不是盲评；样本只有 3 份年报。
- 评测用精确向量检索，比 Chroma 默认的近似检索略乐观。

评测方法和运行方式见 [eval/README.md](eval/README.md)。

## 目录

```text
backend/    解析、切片、检索、改写、生成和 API
frontend/   Streamlit 网页
eval/       评测集、指标、对比脚本和测试
```
