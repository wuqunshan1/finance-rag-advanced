"""解析回答文字：引用的页码、正文里的数字、语言。纯函数，评测和线上共用。"""
import re
from decimal import Decimal

_LIST = r"\d+(?:\s*(?:[、,，和及&~～-]|and)\s*\d+)*"
PAGE_REF = re.compile(rf"第\s*({_LIST})\s*页|\b(?:pages?|pp?\.)\s*({_LIST})", re.I)
LABEL = r"(?:引用|citations?|references?)\s*[:：]"
FILE_NAME = re.compile(r"[\w.-]+\.pdf", re.I)

UNITS = {
    "万亿": 10**12, "亿": 10**8, "千万": 10**7, "百万": 10**6, "万": 10**4,
    "trillion": 10**12, "billion": 10**9, "bn": 10**9, "million": 10**6, "thousand": 10**3,
}
QUANTITY = re.compile(
    r"(约|大约|近|超过|about|around|approximately|nearly|over)?\s*[$¥￥]?(\d[\d,]*(?:\.\d+)?)\s*"
    r"(%|个?百分点|percentage points?|万亿|亿|千万|百万|万|trillion|billion|bn|million|thousand)?", re.I)
# 日期、季度、报表编号和列表序号不是需要核对来源的数字
NOT_QUANTITY = re.compile(
    r"^\s*\d+[.、)）]\s|(?:19|20)\d{2}\s*年?\s*\d{1,2}\s*月(?:\s*\d{1,2}\s*日)?|\d{1,2}\s*月\s*\d{1,2}\s*日"
    r"|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}\b"
    r"|(?<![\d,.])(?:19|20)\d{2}(?![\d,.]*\d|\s*(?:%|万|亿|百万|million|billion))|\bQ[1-4]\b|\b10-[KQ]\b", re.I | re.M)


def cited_pages(answer: str) -> set[int]:
    return {int(n) for groups in PAGE_REF.findall(answer) for n in re.findall(r"\d+", "".join(groups))}


def strip_citation(answer: str) -> str:
    """去掉页码、文件名和末行的引用，免得被当成答案里的数字；正文中间写了“引用：”也不会丢掉后文。"""
    answer = re.sub(rf"{LABEL}[^\n]*\Z", "", answer.rstrip(), flags=re.I)
    return re.sub(LABEL, "", PAGE_REF.sub("", FILE_NAME.sub("", answer)), flags=re.I)


def quantities(answer: str) -> list[tuple[str, Decimal, str, Decimal]]:
    """正文里的数字：（原样文字, 换算后的数值, percent 或 amount, 允许的误差）。10 以内的整数不算。"""
    found = []
    for about, digits, unit in QUANTITY.findall(NOT_QUANTITY.sub(" ", strip_citation(answer))):
        number, unit = Decimal(digits.replace(",", "")), unit.lower()
        percent = unit == "%" or "百分点" in unit or unit.startswith("percentage")
        if not unit and number == number.to_integral() and number <= 10:
            continue
        plain = digits.replace(",", "")
        step = Decimal(1).scaleb(-len(plain.partition(".")[2]))
        if about and not percent and number >= 100 and "." not in plain:
            step = max(step, Decimal(10) ** (len(plain) - len(plain.rstrip("0"))) / 2)  # “约 39,000”按四舍五入处理
        scale = 1 if percent else UNITS.get(unit, 1)
        found.append((digits + ("%" if percent else unit), number * scale, "percent" if percent else "amount", step * scale))
    return found


def language(text: str) -> str | None:
    """zh、en；太短判断不了时返回 None。"""
    chinese = len(re.findall(r"[\u4e00-\u9fff]", text))
    words = len(re.findall(r"[A-Za-z]{2,}", text))
    if chinese > words:
        return "zh"
    return "en" if words >= 3 else ("zh" if chinese else None)
