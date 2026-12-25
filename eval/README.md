# RAG 评测

对比纯向量、BM25、混合检索，测的是 `backend/` 里的真实代码。默认离线，不会调用 OpenAI。

## 运行（在项目根目录）

```bash
.venv/bin/python -m unittest eval.tests.test_eval
.venv/bin/python eval/run_eval.py --questions eval/questions/smoke_nova.jsonl --modes bm25
```

三种方式对比要用向量，会产生费用。先估算，再运行：

```bash
.venv/bin/python eval/run_eval.py --questions 题目.jsonl --modes vector bm25 hybrid --answers --estimate
.venv/bin/python eval/run_eval.py --questions 题目.jsonl --modes vector bm25 hybrid --answers --allow-api
```

向量会缓存到 `eval/cache/`，重复运行不再收费；生成答案每次都会收费。结果保存在 `eval/results/`。

`hybrid` 是当前线上用的 RRF 合并；`hybrid_old` 是修改前的加权合并，保留在 `eval/baseline.py` 里做对照。

加 `--rewrite` 会先结合历史改写追问再检索，与线上 `/ask` 一致；改写结果缓存在 `eval/cache/rewrites.json`。

## 准备年报

仓库不包含 PDF。运行真实年报评测前，从各公司官网或交易所下载 2025 年年度报告，按下面的文件名放进 `data/pdfs/`：

- 恒生电子：`hundsun_2025_annual_report.pdf`
- 同花顺：`hithink_2025_annual_report.pdf`
- PayPal：`paypal_2025_annual_report.pdf`

题目按 PDF 页码标注，不同版本的 PDF 页码可能不同；运行时会检查原文是否在标注的页上。
`smoke_nova.jsonl` 用的虚构年报也没有放进仓库。单元测试不需要任何 PDF。

## 指标

- **Recall@k**：前 k 个片段覆盖了多少比例的标注证据。
- **MRR@5**：前 5 个片段里，第一个含证据的片段排名的倒数。
- **答案得分**：数字题按数值和单位比对，要点题按命中要点的比例，无答案题看是否拒答。规则偏宽松，需要抽查。
- **95% 区间**：混合检索与其他方式的差值范围。包含 0 就不能说有提升。

## 题目格式

每行一题。`evidence` 是“页码 + 原文短句”，不超过 100 字，运行时会检查原文是否真的在那一页。
同一事实在多处出现时，其他出处写进 `alts`，检索到任意一处都算对。
页码是 PDF 的第几页，不是印在页脚上的页码。表格题按 PDF 提取出的文字顺序抄写。

| 字段 | 说明 |
|---|---|
| `split` | `dev` 用来调参数；`test` 只在最后跑，对外只报告 `test` 的结果 |
| `type` | 数值、原因、计算、比较、列举、追问、无答案 |
| `history` | 追问题的上文 |
| `reference` | 给人看的标准答案和计算过程，不参与判分 |
| `answer.kind` | `number`（带 `value`、`unit`、`rel_tol`）、`points`（每组命中一个词即可）、`abstain` |

`unit` 取 `percent` 或 `amount`；金额写成完整数值，例如 12.2 亿写 `1220000000`。

## 真实年报的出题计划（50 题，dev 20 / test 30）

| 题型 | 题数 | 主要考什么 |
|---|---|---|
| 数值 | 14 | 表格和精确数字 |
| 原因 | 8 | 语义检索 |
| 计算 | 8 | 需要两处数据；以后加计算工具时做对比 |
| 比较 | 6 | 跨页取证 |
| 列举 | 4 | 证据是否找全 |
| 追问 | 5 | 是否会结合上文 |
| 无答案 | 5 | 是否会编造 |

## 已知限制

- `reports_2025.jsonl` 由 Claude 起草并对照原页复核，**没有经过人工核对**；对外写结果前应至少人工抽查一部分。
- 比较题只看关键词或差额，不会检查“谁更高”说反了没有；`hundsun-13`、`hithink-12`、`paypal-11` 的回答要人工看一眼。
- `smoke_nova.jsonl` 只有一份 3 页的虚构年报，切成 10 段。候选数是 12，等于取回全文，所以只能检查流程，**结果不代表真实效果**。
- 这份年报末尾写着“某类问题应引用第几页”，也会干扰检索。
- 向量检索用精确余弦代替 Chroma 的近似索引。同一片段的打分一致，但 Chroma 默认的 `hnsw:search_ef` 是 10，
  小于候选数 12，会漏掉部分结果（随机向量测试中找回 67.5%~99.4%，设为 100 后都是 100%）。
  所以向量和混合检索的评测结果会比线上略乐观，改进时应在 `index_store.py` 里调大这个值。
- 一题只对应一份文档，暂不支持跨公司提问（当前后端也不支持）。
