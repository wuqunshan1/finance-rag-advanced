"""核对数字在原文里的含义：它所在那一行叫什么、在第几列，和模型写的指标、期间是否一致。

只在有把握时报问题；看不出行名或表头时不报。纯函数，不调用模型。
"""
import re
from dataclasses import dataclass
from decimal import Decimal

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
YEAR = r"((?:19|20)\d{2})"
# 相邻两列的年份表头：2025 年度 2024 年度、2025 年12 月31 日 2024 年12 月31 日、2025 2024
_END = r"\s*(?:年\s*(?:度|末|12\s*月\s*31\s*日)?)?"
YEAR_HEADER = re.compile(rf"(?<!\d){YEAR}{_END}\s+{YEAR}{_END}(?!\d)")
QUARTER_HEADER = re.compile(r"第一季度.{0,40}?第二季度.{0,40}?第三季度.{0,40}?第四季度", re.S)
QUARTER = re.compile(r"(?<!\d)([一二三四1-4])\s*季度|\bQ([1-4])\b", re.I)
QUARTER_NAMES = "一二三四"
FIRST_HALF = re.compile(r"上半年|半年度|1\s*[-~至—]\s*6\s*月|\bfirst half\b|\bH1\b", re.I)
SECOND_HALF = re.compile(r"下半年|7\s*[-~至—]\s*12\s*月|\bsecond half\b|\bH2\b", re.I)

PARENT_SHARE = re.compile(r"归母|归属于")
RECURRING = re.compile(r"扣非|扣除非经常")
# 问题问的是整体，模型却用了其中一部分：（问题里的整体, 指标里的部分）
PARTS = [
    (re.compile(r"负债"), re.compile(r"(?:非)?流动负债")),
    (re.compile(r"资产"), re.compile(r"(?:非)?流动资产")),
    (re.compile(r"\bliabilit", re.I), re.compile(r"\b(?:non-?)?current liabilit", re.I)),
    (re.compile(r"\bassets\b", re.I), re.compile(r"\b(?:non-?)?current assets\b", re.I)),
    (re.compile(r"研发人员"), re.compile(r"(?:产品)?技术人员")),
    (re.compile(r"净利"), RECURRING),
]


WHOLE_COMPANY = re.compile(r"(?:公司|整体|合并)*(?:营业|主营业务)?(?:总)?(?:收入|成本)(?:合计|总额)?")
TOTAL = re.compile(r"收入|成本|合计|总计|小计|整体|总额|revenue|sales|cost|total", re.I)


@dataclass
class Place:
    """一个数字在原文里的一处位置。"""
    label: str  # 行名；行名换行时包括上面几行
    column: int  # 这一行的第几个数字，从 0 开始
    width: int  # 这一行有几个数字（不算百分比）
    before: str  # 这一行之前的文字，用来找表头
    own: str  # 只有这一行里的行名，不含上面几行

    @property
    def name(self) -> str:
        """行名够完整就只看这一行，免得把上面的表头也算进来。"""
        return self.own if len(re.findall(r"[\u4e00-\u9fff]", self.own)) >= 4 or re.search(r"[A-Za-z]{4}", self.own) else self.label


def places(text: str, number: Decimal) -> list[Place]:
    lines, found = text.split("\n"), []
    for i, line in enumerate(lines):
        columns = [m for m in NUMBER.finditer(line) if _is_column(line, m)]
        # 行名后面的 (1) 可能是脚注也可能是负数，分不清就不判断列
        footnote = columns and re.match(r"\d{1,2}\)", line[columns[0].start():]) and line[: columns[0].start()].endswith("(")
        for column, match in enumerate(columns):
            if Decimal(match.group().replace(",", "")) == number:
                own = line[: columns[0].start()]
                found.append(Place(_label(lines, i, own), column, 0 if footnote else len(columns), "\n".join(lines[:i]), own.strip()))
    return found


def metric_problem(metric: str, spots: list[Place], question: str = "") -> str | None:
    """模型写的指标和原文的行名对不上。有一处对得上就算通过。"""
    problems = [_label_problem(metric, spot.label) or _segment_problem(metric, spot, question) for spot in spots]
    return problems[0] if problems and all(problems) else None


def pair_problem(income: list[Place], cost: list[Place]) -> str | None:
    """收入减成本时，两个数字要来自同一项业务。只在两边都是分业务的行时判断。"""
    a, b = ({spot.name for spot in side if spot.width >= 2} for side in (income, cost))
    if not a or not b or a & b or any(TOTAL.search(label) for label in a | b):
        return None
    return f"收入是“{min(a)[-20:]}”的，成本是“{min(b)[-20:]}”的，不是同一项业务"


def question_problem(metric: str, question: str) -> str | None:
    """指标本身没写错，但不是问题要的那个。"""
    for whole, part in PARTS:
        if (used := part.search(metric)) and whole.search(question) and not part.search(question):
            return f"问题问的是{whole.search(question).group()}，不是{used.group()}，两者范围不同"
    if "净利润" in metric and not PARENT_SHARE.search(metric) and not RECURRING.search(metric):
        bare = re.sub(r"(?:归母|归属于[^，。？]{0,12}?的?)净利润?", "", question)
        if PARENT_SHARE.search(question) and "净利" not in bare:
            return "问题问的是归母净利润，不是包含少数股东损益的净利润"
    return None


def period_problem(period: str, spots: list[Place], report_year: int | None) -> str | None:
    """季度表和两年对比表里，数字所在的列和模型写的期间对不上。"""
    problems = [_column_problem(period, spot, report_year) for spot in spots]
    return problems[0] if problems and all(problems) else None


def quarters(text: str) -> set[int]:
    """文字里提到的季度，上半年、下半年换算成对应的两个季度。"""
    found = {QUARTER_NAMES.find(a) + 1 or int(a) if a else int(b) for a, b in QUARTER.findall(text)}
    return found | ({1, 2} if FIRST_HALF.search(text) else set()) | ({3, 4} if SECOND_HALF.search(text) else set())


def half_year(text: str) -> set[int]:
    return quarters(text) if FIRST_HALF.search(text) or SECOND_HALF.search(text) else set()


def report_year(texts: list[str]) -> int | None:
    """年报所属年度，取自封面或页眉。"""
    pattern = re.compile(rf"{YEAR}\s*年\s*年度报告|{YEAR}\s+Annual\s+Report|fiscal year ended\s+\w+\s+\d+,\s*{YEAR}", re.I)
    if match := next(filter(None, map(pattern.search, texts)), None):
        return int(next(filter(None, match.groups())))
    return None


def _is_column(line: str, match: re.Match) -> bool:
    """去掉百分比、附注编号（七、76）、日期、行首序号，以及行名里的数字（30 岁以下、30~40 岁）。"""
    before, after = line[: match.start()], line[match.end():].lstrip()
    if (len(match.group()) <= 3 and re.fullmatch(r"[\d\s~～\-—至]*", before)
            and re.match(r"[\d\s~～\-—至]*[\u4e00-\u9fff]", after)):
        return False
    return not (after.startswith(("%", "年", "月", "日", "、")) or before.endswith("、")
                or re.fullmatch(r"\s*[（(]?", before) and re.match(r"[.．)）]\s*\D", after))


def _label(lines: list[str], row: int, own: str) -> str:
    own = re.split(r"[。；]", own)[-1]
    parts = [own]
    for line in reversed(lines[max(0, row - 3) : row]):
        if re.search(r"\d[\d,]*\.\d|\d,\d{3}|[。；]", line):  # 上一行已经是别的数据或句子
            break
        parts.insert(0, line)
    return re.sub(r"\s+", "", "".join(parts))


def _label_problem(metric: str, label: str) -> str | None:
    if PARENT_SHARE.search(metric) and "净利润" in label and not PARENT_SHARE.search(label):
        return "原文这一行是“净利润”，包含少数股东损益，不是归属于母公司股东的净利润"
    if "净利" in metric and not RECURRING.search(metric) and RECURRING.search(label):
        return "原文这一行是扣除非经常性损益后的净利润"
    if "研发人员" in metric and re.search(r"技术人员|员工|职工", label) and "研发" not in label:
        return f"原文写的是“{label[-20:]}”，不是研发人员"
    return None


def _segment_problem(metric: str, spot: Place, question: str) -> str | None:
    """写的是公司整体的收入或成本，数字却在某项业务的那一行。"""
    label = re.sub(r"[^\u4e00-\u9fff]", "", spot.label)
    if spot.width < 2 or len(label) < 3 or not WHOLE_COMPANY.fullmatch(re.sub(r"\s", "", metric)) or TOTAL.search(label):
        return None
    if any(label[i : i + 4] in question for i in range(max(1, len(label) - 3))):
        return None  # 问的就是这项业务
    return f"原文这一行是“{label[-20:]}”这项业务的数据，不是公司整体的{metric}"


def _column_problem(period: str, spot: Place, report_year: int | None) -> str | None:
    claimed_years = {int(y) for y in re.findall(rf"(?<!\d){YEAR}", period)}
    header = None
    for header in QUARTER_HEADER.finditer(spot.before):
        pass
    if header and spot.width in (4, 8):
        quarter = spot.column % 4 + 1
        year = report_year
        if spot.width == 8:
            pair = [m for m in YEAR_HEADER.finditer(spot.before)]
            year = int(pair[-1].group(spot.column // 4 + 1)) if pair else None
        actual = f"{year or ''}{'年' if year else ''}第{QUARTER_NAMES[quarter - 1]}季度"
        if quarters(period) != {quarter} or (year and claimed_years and claimed_years != {year}):
            return f"按表头，这个数字是{actual}的，不是{period}的"
        return None
    if header or spot.width < 2 or spot.column > 1 or len(claimed_years) != 1:
        return None
    pairs = list(YEAR_HEADER.finditer(spot.before))
    if not pairs or int(pairs[-1].group(1)) - int(pairs[-1].group(2)) != 1:
        return None
    year = int(pairs[-1].group(spot.column + 1))
    return None if claimed_years == {year} else f"按表头，这个数字是 {year} 年的，不是{period}的"
