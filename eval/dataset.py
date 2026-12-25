"""读取并校验评测题。证据用“页码 + 原文短句”标注，不依赖切片编号，
所以改了切片大小或解析方式后，题目不用重标。"""
import json
from pathlib import Path

from eval.metrics import normalize, sources

# 短于默认 overlap（120 字），保证按默认参数切片时证据不会被切断。
MAX_QUOTE = 100
KINDS = {"number", "points", "abstain"}


def load_questions(path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def validate(questions: list[dict], pages_by_doc: dict[str, dict[int, str]]) -> list[str]:
    """返回问题列表；空列表表示全部通过。"""
    errors, seen = [], set()
    for q in questions:
        qid, answer = q["id"], q["answer"]
        if qid in seen:
            errors.append(f"{qid}: 编号重复")
        seen.add(qid)
        if answer["kind"] not in KINDS:
            errors.append(f"{qid}: 未知答案类型 {answer['kind']}")
        if (answer["kind"] == "abstain") != (not q["evidence"]):
            errors.append(f"{qid}: 只有“无答案”题可以没有证据")
        pages = pages_by_doc.get(q["doc"])
        if pages is None:
            errors.append(f"{qid}: 找不到文档 {q['doc']}")
            continue
        for ev in (s for item in q["evidence"] for s in sources(item)):
            quote = normalize(ev["quote"])
            if not quote:
                errors.append(f"{qid}: 证据为空")
            elif len(quote) > MAX_QUOTE:
                errors.append(f"{qid}: 证据超过 {MAX_QUOTE} 字，可能被切片切断")
            elif quote not in normalize(pages.get(ev["page"], "")):
                errors.append(f"{qid}: 第 {ev['page']} 页没有这句原文：{ev['quote']}")
    return errors
