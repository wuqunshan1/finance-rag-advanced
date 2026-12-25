"""从年报原文里找公司名称，用来判断问题问的是哪家公司、该查哪份年报。不调用模型。"""
import re

# A 股年报“公司信息”一栏的固定写法：标签一行，内容在下一行或冒号后
LABELS = [
    r"公司的中文简称", r"公司简称", r"公司的中文名称", r"公司的外文名称缩写(?:（如有）)?", r"公司的外文名称(?:（如有）)?",
]
REGISTRANT = re.compile(r"^[ \t]*(\S[^\n]{1,80}?)\s*\n\s*\(Exact name of registrant", re.I | re.M)  # 美股 10-K 封面
SUFFIX = re.compile(
    r"(?:股份)?有限(?:责任)?公司$|[\s,]*\b(?:holdings?|incorporated|inc|corporation|corp|company|co|limited|ltd|plc)\b\.?$", re.I)
# 问的不只是点名的公司时，不限制能查哪些年报。“其他收益”这类科目名不算
OTHERS = re.compile(
    r"其[他它]\s*(?:公司|[几两二三\d]*家)|另外?[一几两二三\d]+家|(?:哪|各|每|[两二三几\d])家|(?:哪些|哪个|各|所有|全部|每个)公司|同行"
    r"|\b(?:which|other|all|each|every|both) (?:of the )?compan|\bpeers?\b|\bothers\b", re.I)


def company_names(texts: list[str]) -> list[str]:
    """按出现顺序传入全文片段，返回公司名称，最常用的简称在最前；找不到就返回空列表。"""
    names: list[str] = []
    for label in LABELS:
        pattern = re.compile(rf"{label}[ \t]*(?:[:：][ \t]*|\n\s*)([^\n]{{2,80}})")
        if match := next(filter(None, map(pattern.search, texts)), None):
            names.append(match.group(1).strip())
    if match := next(filter(None, map(REGISTRANT.search, texts)), None):
        names += [match.group(1).strip()]
    short = [_strip_suffix(name) for name in names]
    if not re.search(r"[\u4e00-\u9fff]", "".join(names)):
        names = short + names  # 英文名平时不带 Holdings, Inc.
    unique: dict[str, str] = {}
    for name in names + short:
        if len(name) >= 2:
            unique.setdefault(name.lower(), name)
    return list(unique.values())


def mentions(text: str, names: list[str]) -> bool:
    """文字里有没有提到这家公司。英文按整词匹配，不分大小写。"""
    return any(
        name in text if re.search(r"[\u4e00-\u9fff]", name)
        else re.search(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", text, re.I)
        for name in names)


def _strip_suffix(name: str) -> str:
    while (shorter := SUFFIX.sub("", name).rstrip(" ,.")) and shorter != name:
        name = shorter
    return name
