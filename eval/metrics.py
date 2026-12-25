"""检索指标和答案判分，纯函数，不联网。"""
import math
import random
import re
import unicodedata


def normalize(text: str) -> str:
    """统一全半角和大小写，并去掉所有空白（PDF 换行位置不影响匹配）。"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).lower()


def sources(ev: dict) -> list[dict]:
    """一条证据的所有等价出处：同一事实在年报里常重复出现，找到任意一处都算对。"""
    return [ev, *ev.get("alts", [])]


def covers(chunk: dict, ev: dict) -> bool:
    text = normalize(chunk["text"])
    return any(chunk["page"] == s["page"] and normalize(s["quote"]) in text for s in sources(ev))


def recall_at_k(results: list[dict], evidence: list[dict], k: int) -> float:
    """前 k 个片段覆盖了多少比例的证据。"""
    return sum(any(covers(c, ev) for c in results[:k]) for ev in evidence) / len(evidence)


def mrr(results: list[dict], evidence: list[dict], k: int) -> float:
    """前 k 个片段里，第一个含证据的片段排名的倒数。"""
    for rank, chunk in enumerate(results[:k], start=1):
        if any(covers(chunk, ev) for ev in evidence):
            return 1 / rank
    return 0.0


def paired_bootstrap(a: list[float], b: list[float], n: int = 5000, seed: int = 0) -> tuple[float, float]:
    """同一批题上 a - b 的平均差的 95% 区间；区间包含 0 就不能说 a 更好。"""
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


SCALE = {"万亿": 1e12, "亿": 1e8, "千万": 1e7, "百万": 1e6, "万": 1e4,
         "trillion": 1e12, "billion": 1e9, "bn": 1e9, "million": 1e6, "thousand": 1e3}
NUMBER = re.compile(
    r"([-−]?\d[\d,]*(?:\.\d+)?)\s*(%|万亿|亿|千万|百万|万|trillion|billion|bn|million|thousand)?", re.I)
REFUSAL = re.compile(
    r"没有足够信息|信息不足|(?:未|没有)(?:明确|单独|直接|具体)?(?:提及|提到|披露|提供|说明|给出|列出)|无法(?:确定|回答|得知)"
    r"|not enough information|insufficient information|no information|(?:not|n't) (?:\w+ )?(?:mention|disclose|provide|contain|specify)", re.I)


def extract_numbers(text: str) -> list[tuple[float, str]]:
    found = []
    for raw, unit in NUMBER.findall(unicodedata.normalize("NFKC", text)):
        value = float(raw.replace(",", "").replace("−", "-"))
        unit = unit.lower()
        found.append((value, "percent") if unit == "%" else (value * SCALE.get(unit, 1), "amount"))
    return found


def strip_citation(answer: str) -> str:
    """去掉末尾“引用：第 x 页”，免得页码被当成答案里的数字。"""
    return re.sub(r"(?:引用|citations?|references?)\s*[:：].*\Z", "", answer, flags=re.I | re.S)


def grade_answer(answer: str, gold: dict) -> float:
    """0 到 1 分。自动判分偏宽松，最终数字要人工抽查。"""
    body = strip_citation(answer)
    if gold["kind"] == "abstain":
        return float(bool(REFUSAL.search(body)))
    if gold["kind"] == "number":
        return float(any(unit == gold["unit"] and math.isclose(value, gold["value"], rel_tol=gold["rel_tol"])
                         for value, unit in extract_numbers(body)))
    low = body.lower()
    return sum(any(alt.lower() in low for alt in group) for group in gold["points"]) / len(gold["points"])
