"""对比纯向量、BM25、混合检索。

默认离线：不调用 OpenAI。只有加 --allow-api 才会用密钥，且会先打印估算费用。
切片、BM25、合并、排序都直接调用 backend 里的代码，测的就是项目本身。
向量检索用精确余弦代替 Chroma 的近似索引，打分公式与 index_store.vector_search 相同。
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.bm25 import BM25Index  # noqa: E402
from backend.chunker import chunk_pages  # noqa: E402
from eval.baseline import chunk_pages_old  # noqa: E402
from eval.dataset import load_questions, validate  # noqa: E402
from eval.metrics import covers, grade_answer, mrr, paired_bootstrap, recall_at_k  # noqa: E402

MODES = ["vector", "bm25", "hybrid_old", "hybrid"]
KS = [1, 3, 5]
CACHE = ROOT / "eval" / "cache"
# 美元 / 百万 token，仅用于估算；以 OpenAI 官网价格为准。
PRICE = {"embed": 0.02, "in": 0.15, "out": 0.60}


class CachedEmbedder:
    """向量按“模型 + 文本”缓存到本地，重复运行不再收费。"""

    def __init__(self, client, model: str, cache_dir: Path = CACHE):
        self.client = client  # None 表示离线，只能读缓存
        self.path = cache_dir / f"emb_{model}.jsonl"
        self.data = {}
        if self.path.exists():
            with self.path.open() as f:
                self.data = dict(json.loads(line) for line in f)

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    def missing(self, texts: list[str]) -> list[str]:
        return [t for t in dict.fromkeys(texts) if self.key(t) not in self.data]

    def embed(self, texts: list[str]) -> list[list[float]]:
        todo = self.missing(texts)
        if todo and self.client is None:
            raise RuntimeError(f"{len(todo)} 段文本没有向量缓存；离线模式只能跑 --modes bm25")
        for i in range(0, len(todo), 64):
            batch = todo[i:i + 64]
            new = {self.key(t): v for t, v in zip(batch, self.client.embed_texts(batch), strict=True)}
            self.data.update(new)
            # 每批追加写入：中途断网也不会丢掉已付费的向量
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.writelines(json.dumps(item) + "\n" for item in new.items())
        return [self.data[self.key(t)] for t in texts]


class CachedRewriter:
    """追问改写结果的本地缓存；提示词、模型或对话变了会重新生成。"""

    def __init__(self, rewriter, model: str, cache_dir: Path = CACHE):
        self.rewriter = rewriter  # None 表示离线，只能读缓存
        self.model = model
        self.path = cache_dir / "rewrites.json"
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.calls = 0

    def rewrite(self, question: str, history: list[dict]) -> str:
        if not history:
            return question
        from backend.rewrite import build_messages
        raw = json.dumps([self.model, build_messages(question, history)], ensure_ascii=False)
        key = hashlib.sha256(raw.encode()).hexdigest()
        if key not in self.data:
            if self.rewriter is None:
                raise RuntimeError("有追问还没有改写缓存；需要加 --allow-api")
            self.data[key] = self.rewriter.rewrite(question, history)
            self.calls += 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
        return self.data[key]


def vector_search(chunks, vectors, query_vec, top_k):
    m, q = np.asarray(vectors), np.asarray(query_vec)
    distances = 1 - m @ q / (np.linalg.norm(m, axis=1) * np.linalg.norm(q))
    scored = [{**chunk, "vector_distance": float(d), "vector_score": float(1 / (1 + d))}
              for chunk, d in zip(chunks, distances, strict=True)]
    return sorted(scored, key=lambda c: c["vector_distance"])[:top_k]


def retrieve(mode, question, chunks, bm25, vectors, query_vec, candidate_k):
    if mode == "bm25":
        return bm25.search(question, top_k=candidate_k)
    vec = vector_search(chunks, vectors, query_vec, candidate_k)
    if mode == "vector":
        return vec
    keyword = bm25.search(question, top_k=candidate_k)
    if mode == "hybrid_old":
        from eval.baseline import merge_results, rerank
        return rerank(question, merge_results(vec, keyword))
    from backend.retrieval import fuse_rrf
    return fuse_rrf(vec, keyword)


def evaluate(questions, chunks_by_doc, modes, embedder=None, generator=None, candidate_k=12, top_k=5,
             rewriter=None):
    """返回逐题结果。传入 rewriter 时与线上 /ask 一致，先结合历史改写追问再检索。"""
    search = {q["id"]: rewriter.rewrite(q["question"], q["history"]) if rewriter else q["question"] for q in questions}
    index = {}
    for doc, chunks in chunks_by_doc.items():
        need_vec = any(m != "bm25" for m in modes)
        index[doc] = (BM25Index(chunks), embedder.embed([c["text"] for c in chunks]) if need_vec else None)
    query_vecs = {}
    if any(m != "bm25" for m in modes):
        texts = [search[q["id"]] for q in questions]
        query_vecs = dict(zip(texts, embedder.embed(texts), strict=True))

    rows = []
    for q in questions:
        chunks = chunks_by_doc[q["doc"]]
        bm25, vectors = index[q["doc"]]
        for mode in modes:
            text = search[q["id"]]
            found = retrieve(mode, text, chunks, bm25, vectors, query_vecs.get(text), candidate_k)
            row = {"id": q["id"], "type": q["type"], "lang": q["lang"], "mode": mode, "question": q["question"],
                   "search_question": text, "retrieved": [{"id": c["id"], "page": c["page"]} for c in found[:top_k]]}
            if q["evidence"]:
                row["recall"] = {str(k): recall_at_k(found, q["evidence"], k) for k in KS}
                row["mrr"] = mrr(found, q["evidence"], max(KS))
            if generator:
                row["answer"] = generator.answer(q["question"], found[:top_k], q["history"])
                row["answer_score"] = grade_answer(row["answer"], q["answer"])
            rows.append(row)
    return rows


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def report(rows, modes, meta) -> str:
    scored = {m: [r for r in rows if r["mode"] == m and "recall" in r] for m in modes}
    n = len(scored[modes[0]])
    out = ["# 检索评测结果", "", *[f"- {k}：{v}" for k, v in meta.items()], f"- 计入检索指标的题数：{n}", "",
           "| 方式 | " + " | ".join(f"Recall@{k}" for k in KS) + " | MRR@5 | 答案得分 |", "|---|" + "---|" * (len(KS) + 2)]
    for m in modes:
        ans = [r["answer_score"] for r in rows if r["mode"] == m and "answer_score" in r]
        cells = [f"{mean(r['recall'][str(k)] for r in scored[m]):.1%}" for k in KS]
        out.append(f"| {m} | " + " | ".join(cells) + f" | {mean(r['mrr'] for r in scored[m]):.3f} | "
                   + (f"{mean(ans):.1%}" if ans else "未测") + " |")
    if "hybrid" in modes:
        out += ["", "## 混合检索减去其他方式（Recall@5，95% 区间）", ""]
        for m in modes:
            if m != "hybrid":
                a, b = ([r["recall"]["5"] for r in scored[x]] for x in ("hybrid", m))
                lo, hi = paired_bootstrap(a, b)
                verdict = "差异明显" if lo > 0 or hi < 0 else "区间包含 0，不能说有差别"
                out.append(f"- 对 {m}：{mean(a) - mean(b):+.1%}（{lo:+.1%} ~ {hi:+.1%}），{verdict}")
    for field, title in (("type", "题型"), ("lang", "提问语言")):
        out += ["", f"## 按{title}看 Recall@5", "", f"| {title} | 题数 | " + " | ".join(modes) + " |", "|---|---|" + "---|" * len(modes)]
        for value in dict.fromkeys(r[field] for r in scored[modes[0]]):
            part = {m: [r["recall"]["5"] for r in scored[m] if r[field] == value] for m in modes}
            out.append(f"| {value} | {len(part[modes[0]])} | " + " | ".join(f"{mean(part[m]):.1%}" for m in modes) + " |")
    changed = [r for r in rows if r["mode"] == modes[0] and r["search_question"] != r["question"]]
    if changed:
        out += ["", "## 追问改写", ""] + [f"- {r['id']} {r['question']} → {r['search_question']}" for r in changed]
    out += ["", "## Recall@5 没拿满的题", ""]
    out += [f"- [{r['mode']}] {r['id']} {r['question']}：{r['recall']['5']:.0%}"
            for m in modes for r in scored[m] if r["recall"]["5"] < 1] or ["无"]
    return "\n".join(out) + "\n"


def estimate_cost(embed_chars: int, answer_calls: int, context_chars: int) -> float:
    """按 1 字约 1 token 估算；对英文明显偏高，中文大致接近。"""
    tokens_in = answer_calls * (context_chars + 500)
    return (embed_chars * PRICE["embed"] + tokens_in * PRICE["in"] + answer_calls * 400 * PRICE["out"]) / 1e6


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", required=True, type=Path)
    p.add_argument("--modes", nargs="+", choices=MODES, default=["bm25"])
    p.add_argument("--chunk-size", type=int, default=800)
    p.add_argument("--overlap", type=int, default=120)
    p.add_argument("--candidate-k", type=int, default=12)
    p.add_argument("--old-chunks", action="store_true", help="用修改前的切片方法（按字数硬切）")
    p.add_argument("--split", help="只跑某个 split，例如 dev 或 test")
    p.add_argument("--answers", action="store_true", help="同时生成答案并判分（需要 --allow-api）")
    p.add_argument("--rewrite", action="store_true", help="先结合历史改写追问再检索（线上做法）")
    p.add_argument("--allow-api", action="store_true", help="允许使用 OPENAI_API_KEY，会产生费用")
    p.add_argument("--estimate", action="store_true", help="只估算费用，不运行")
    args = p.parse_args()

    from backend.config import OPENAI_CHAT_MODEL, OPENAI_EMBEDDING_MODEL, PDF_DIR
    from backend.pdf_loader import load_pdf_pages

    questions = [q for q in load_questions(args.questions) if not args.split or q["split"] == args.split]
    if not questions:
        sys.exit("没有符合条件的题目")
    pages, chunks = {}, {}
    for doc in dict.fromkeys(q["doc"] for q in questions):
        if not (PDF_DIR / doc).exists():
            sys.exit(f"缺少文件：{PDF_DIR / doc}")
        loaded = load_pdf_pages(PDF_DIR / doc)
        pages[doc] = {x["page"]: x["text"] for x in loaded}
        split_pages = chunk_pages_old if args.old_chunks else chunk_pages
        chunks[doc] = split_pages(loaded, args.chunk_size, args.overlap)
    if errors := validate(questions, pages):
        sys.exit("评测题有问题：\n" + "\n".join(errors))
    cut = [q["id"] for q in questions for ev in q["evidence"] if not any(covers(c, ev) for c in chunks[q["doc"]])]
    if cut:
        print(f"注意：{len(cut)} 条证据被切片切断，任何检索方式都找不到：{cut}")
    print(f"校验通过：{len(questions)} 题，切片数 {({d: len(c) for d, c in chunks.items()})}")
    if min(map(len, chunks.values())) <= args.candidate_k:
        print("注意：有文档的切片数不超过候选数，检索几乎取回全文，结果只能用来检查流程。")

    offline = CachedEmbedder(None, OPENAI_EMBEDDING_MODEL)
    vector = any(m != "bm25" for m in args.modes)
    texts = [c["text"] for cs in chunks.values() for c in cs] + [q["question"] for q in questions]
    cost = estimate_cost(sum(map(len, offline.missing(texts))) if vector else 0,
                         len(questions) * len(args.modes) if args.answers else 0, 5 * args.chunk_size)
    print(f"估算费用：约 ${cost:.4f}")
    if args.estimate:
        return
    if args.answers and not args.allow_api:
        sys.exit("--answers 会调用 OpenAI，需要同时加 --allow-api")

    embedder, generator = offline, None
    rewriter = CachedRewriter(None, OPENAI_CHAT_MODEL) if args.rewrite else None
    if args.allow_api:
        from backend.embeddings import EmbeddingClient
        from backend.rag import AnswerGenerator
        embedder = CachedEmbedder(EmbeddingClient(), OPENAI_EMBEDDING_MODEL)
        if rewriter:
            from backend.rewrite import QuestionRewriter
            rewriter.rewriter = QuestionRewriter()
        generator = AnswerGenerator() if args.answers else None
    try:
        rows = evaluate(questions, chunks, args.modes, embedder, generator, args.candidate_k,
                        rewriter=rewriter)
    except RuntimeError as e:
        sys.exit(str(e))

    meta = {"时间": datetime.now().isoformat(timespec="seconds"), "题目": args.questions.name,
            "文档切片数": sum(map(len, chunks.values())), "切片方法": "旧：按字数" if args.old_chunks else "新：按行并保留表头",
            "切片大小 / 重叠": f"{args.chunk_size} / {args.overlap}",
            "候选数": args.candidate_k, "向量模型": OPENAI_EMBEDDING_MODEL if vector else "未使用",
            "追问改写": f"{OPENAI_CHAT_MODEL}（本次新调用 {rewriter.calls} 次）" if rewriter else "未使用",
            "回答模型": OPENAI_CHAT_MODEL if generator else "未使用"}
    text = report(rows, args.modes, meta)
    out = ROOT / "eval" / "results" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    (out / "report.md").write_text(text, encoding="utf-8")
    (out / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(text + f"\n已保存到 {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
