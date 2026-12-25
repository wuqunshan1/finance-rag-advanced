"""用真实模型跑工具调用评测。会产生费用，必须加 --allow-api。

自动判分只检查答案里有没有应出现的数字，或无答案题有没有拒答；“谁更高”、口径和工具步骤要人工看。
检索与 run_eval.py 一样用精确余弦，需要年报的向量缓存。
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from openai import OpenAI  # noqa: E402

from backend.agent import FinanceAgent  # noqa: E402
from backend.bm25 import BM25Index  # noqa: E402
from backend.chunker import chunk_pages  # noqa: E402
from backend.company import company_names  # noqa: E402
from backend.config import OPENAI_API_KEY, OPENAI_CHAT_MODEL, OPENAI_EMBEDDING_MODEL, PDF_DIR  # noqa: E402
from backend.embeddings import EmbeddingClient  # noqa: E402
from backend.pdf_loader import load_pdf_pages  # noqa: E402
from backend.retrieval import fuse_rrf  # noqa: E402
from backend.source_check import report_year  # noqa: E402
from backend.tools import Toolbox  # noqa: E402
from eval.dataset import load_questions  # noqa: E402
from eval.metrics import extract_numbers, grade_answer, strip_citation  # noqa: E402
from eval.run_eval import PRICE, CachedEmbedder, vector_search  # noqa: E402

REPORTS = {k: f"{k}_2025_annual_report.pdf" for k in ("hundsun", "hithink", "paypal")}


class MeteredClient:
    """统计 token；估算费用超过上限就停。"""

    def __init__(self, client, limit: float):
        self.client, self.limit = client, limit
        self.tokens_in = self.tokens_out = self.calls = 0
        self.lock = threading.Lock()
        self.chat = self.completions = self

    def cost(self) -> float:
        return (self.tokens_in * PRICE["in"] + self.tokens_out * PRICE["out"]) / 1e6

    def create(self, **request):
        with self.lock:
            if self.cost() >= self.limit:
                raise RuntimeError(f"估算费用达到上限 ${self.limit}")
        response = self.client.chat.completions.create(**request)
        with self.lock:
            self.calls += 1
            self.tokens_in += response.usage.prompt_tokens
            self.tokens_out += response.usage.completion_tokens
        return response


def grade(answer: str, expected: list[str]) -> bool:
    if not expected:
        return grade_answer(answer, {"kind": "abstain"}) == 1
    # 只比较大小，不看正负号；容差 0.1%
    found = [abs(value) for value, _ in extract_numbers(strip_citation(answer))]
    wanted = [abs(extract_numbers(text)[0][0]) for text in expected]
    return all(any(abs(f - w) <= w * 0.001 for f in found) for w in wanted)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", type=Path, default=ROOT / "eval/questions/agent_2025.jsonl")
    p.add_argument("--max-cost", type=float, default=0.05)
    p.add_argument("--allow-api", action="store_true")
    args = p.parse_args()
    if not args.allow_api:
        sys.exit("会调用 OpenAI，需要加 --allow-api")

    questions = load_questions(args.questions)
    embedder = CachedEmbedder(EmbeddingClient(), OPENAI_EMBEDDING_MODEL)
    index = {}
    for key, name in REPORTS.items():
        chunks = chunk_pages(load_pdf_pages(PDF_DIR / name))
        if embedder.missing([c["text"] for c in chunks]):
            sys.exit(f"{name} 没有向量缓存，请先跑 run_eval.py")
        index[key] = (chunks, embedder.embed([c["text"] for c in chunks]), BM25Index(chunks))
    companies = {key: company_names([c["text"] for c in chunks]) for key, (chunks, _, _) in index.items()}
    report_years = {key: report_year([c["text"] for c in chunks]) for key, (chunks, _, _) in index.items()}
    lock = threading.Lock()

    def search(key: str, query: str) -> list[dict]:
        chunks, vectors, bm25 = index[key]
        with lock:  # 缓存文件不支持并发写
            vector = embedder.embed([query])[0]
        return fuse_rrf(vector_search(chunks, vectors, vector, 12), bm25.search(query, 12))[:5]

    client = MeteredClient(OpenAI(api_key=OPENAI_API_KEY), args.max_cost)
    out = ROOT / "eval/results" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-agent")
    out.mkdir(parents=True)

    def run(q: dict) -> dict:
        row = {"id": q["id"], "type": q["type"], "question": q["question"], "reference": q["reference"]}
        try:
            result = FinanceAgent(Toolbox(REPORTS, search, companies, report_years), client).ask(q["question"])
            result["contexts"] = [{"source": c["source"], "page": c["page"]} for c in result["contexts"]]
            row |= result | {"auto_correct": grade(result["answer"], q["expected"])}
        except Exception as error:  # 一题失败不影响其他题，失败会记录下来
            row |= {"error": f"{type(error).__name__}", "auto_correct": False}
        with lock, (out / "rows.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(run, questions))
    meta = {"model": OPENAI_CHAT_MODEL, "calls": client.calls, "tokens_in": client.tokens_in,
            "tokens_out": client.tokens_out, "estimated_cost": round(client.cost(), 4),
            "auto_correct": sum(r["auto_correct"] for r in rows), "total": len(rows)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta), out.relative_to(ROOT))


if __name__ == "__main__":
    main()
