"""给模型用的两个工具：查年报、做计算。不依赖 OpenAI，可以单独测试。"""
import re
from collections.abc import Callable
from decimal import Decimal

from backend.answer_text import UNITS, quantities
from backend.company import OTHERS, mentions
from backend.source_check import half_year, metric_problem, pair_problem, period_problem, places, quarters, question_problem

SCALE = {"": 1, **UNITS}
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
VALUE = re.compile(
    r"([-−]?)[$¥￥]?(\d[\d,]*(?:\.\d+)?)(%|万亿|亿|千万|百万|万|trillion|billion|million|thousand)?"
    r"(?:美元|人民币|元|人|usd|dollars)?",
    re.I,
)
OPERATIONS = {
    "growth_rate": "增长率（%），values 依次为 [本期, 上期]",
    "difference": "相减，values 依次为 [被减数, 减数]",
    "percentage": "占比（%），values 依次为 [部分, 整体]",
    "margin": "利润率（%），即（收入−成本）÷收入，values 依次为 [收入, 成本]，两者必须是同一项业务或都是公司整体",
    "divide": "相除，values 依次为 [被除数, 除数]",
    "sum": "求和，values 为两个或更多数字",
}


BASES = ["合并", "母公司", "其他"]
STATEMENT = re.compile(r"(合并|母公司)(?:资产负债表|利润表|现金流量表|财务报表)")


class ToolError(Exception):
    """参数有问题。错误信息会返回给模型，让它改正后重试。"""


def parse_value(text: str) -> tuple[Decimal, Decimal, str]:
    """返回（原文数字，换算后的数值，单位类型）。"""
    match = VALUE.fullmatch(re.sub(r"\s+", "", str(text)))
    if not match:
        raise ToolError(f"无法识别数字：{text}")
    sign, digits, unit = match.groups()
    raw = Decimal(digits.replace(",", ""))
    value = -raw if sign else raw
    if unit == "%":
        return raw, value, "percent"
    return raw, value * SCALE[(unit or "").lower()], "amount"


def calculate(operation: str, values: list[str]) -> dict:
    if operation not in OPERATIONS:
        raise ToolError(f"不支持的计算：{operation}，可用：{'、'.join(OPERATIONS)}")
    if not isinstance(values, list) or (len(values) < 2 if operation == "sum" else len(values) != 2):
        raise ToolError(f"{operation} 的参数不对：{OPERATIONS[operation]}")
    parsed = [parse_value(value) for value in values]
    units = {unit for _, _, unit in parsed}
    if len(units) > 1:
        raise ToolError("不能把百分比和普通数字放在一起计算")
    numbers = [value for _, value, _ in parsed]
    a, b = numbers[0], numbers[1]
    if (operation in ("growth_rate", "percentage", "divide") and b == 0) or (operation == "margin" and a == 0):
        raise ToolError("除数为 0，无法计算")

    unit = "percentage_point" if units == {"percent"} else "amount"
    if operation == "growth_rate":
        result, unit = (a - b) / abs(b) * 100, "percent"
    elif operation == "percentage":
        result, unit = a / b * 100, "percent"
    elif operation == "margin":
        result, unit = (a - b) / a * 100, "percent"
    elif operation == "divide":
        result, unit = a / b, "ratio"
    elif operation == "difference":
        result = a - b
    else:
        result = sum(numbers)
        unit = "percent" if units == {"percent"} else unit
    output = {"operation": operation, "values": values, "result": f"{result:,.2f}", "unit": unit}
    if unit == "ratio" and abs(result) < 10:  # 0.71 会丢掉精度，小的比值多留两位并给出百分数
        output |= {"result": f"{result:,.4f}", "as_percent": f"{result * 100:,.2f}%"}
    return output


def to_decimal(text: str) -> Decimal:
    return Decimal(text.replace(",", ""))


def years(period: str) -> set[str]:
    return set(re.findall(r"(?:19|20)\d{2}", period))


def has_number(text: str, number: Decimal) -> bool:
    return any(Decimal(n.replace(",", "")) == number for n in NUMBER.findall(text))


def excerpt(text: str, number: Decimal, width: int = 80) -> str:
    """数字前后的原文，方便模型复查它是哪个指标、哪一年。"""
    match = next(m for m in NUMBER.finditer(text) if Decimal(m.group().replace(",", "")) == number)
    return re.sub(r"\s+", " ", text[max(0, match.start() - width) : match.end() + width])


class Toolbox:
    """一次提问用一个实例，记录查到的原文和算过的结果，供核对来源。"""

    def __init__(self, documents: dict[str, str], search: Callable[[str, str], list[dict]],
                 companies: dict[str, list[str]] | None = None,
                 report_years: dict[str, int | None] | None = None) -> None:
        self.documents = documents  # collection_name -> 文件名
        self.companies = {k: names for k, names in (companies or {}).items() if k in documents and names}
        self.report_years = {k: y for k, y in (report_years or {}).items() if k in documents and y}
        self.question = ""
        self.attempts: set[tuple] = set()  # 算过的式子
        self.warned: set[tuple] = set()  # 已经拒绝过一次的数字
        self.asked: set[str] = set()  # 问题点名的公司对应的文档
        self.only_asked = False  # 问题只问点名的公司，不能查别家的年报
        self.search = search
        self.passages: dict[str, list[dict]] = {}  # collection_name -> 检索到的片段
        self.given_numbers: set[Decimal] = set()  # 用户问题里的数字
        self.calculations: list[dict] = []

    @property
    def contexts(self) -> list[dict]:
        return [item for items in self.passages.values() for item in items]

    def label(self, document_id: str) -> str:
        """公司简称；认不出公司时用文件名。"""
        return self.companies.get(document_id, [self.documents[document_id]])[0]

    def describe(self) -> str:
        lines = []
        for key, name in self.documents.items():
            names = self.companies.get(key)
            lines.append(f"- {key}：{names[0]}的年报（公司名称：{'、'.join(names)}；文件：{name}）" if names else f"- {key}：{name}")
        return "\n".join(lines)

    def schemas(self) -> list[dict]:
        which = "年报对应的公司：" + "；".join(f"{key} 是 {self.label(key)}" for key in self.documents)
        operand = {
            "type": "object",
            "properties": {
                "value": {
                    "type": "string",
                    "description": "照抄原文数字并带单位，例如 1,231,182,835.03、57.83 亿、$1.79 trillion、78.43%",
                },
                "metric": {"type": "string", "description": "原文里的指标名称，例如 营业收入"},
                "period": {"type": "string", "description": "这个数字所属的期间，例如 2025年、2025年第四季度、2025年末"},
                "basis": {
                    "type": "string",
                    "enum": BASES,
                    "description": "报表口径。公司整体数据用“合并”；取自母公司报表的用“母公司”；分业务、人数等用“其他”",
                },
                "document_id": {"type": "string", "enum": list(self.documents), "description": which},
                "page": {"type": "integer", "description": "数字所在页。数字来自之前的计算结果或用户问题时，省略 document_id 和 page"},
            },
            "required": ["value", "metric", "period", "basis"],
        }
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_report",
                    "description": "在一份年报里检索原文片段。涉及多家公司或多个指标时，分别检索。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "document_id": {"type": "string", "enum": list(self.documents), "description": which},
                            "query": {"type": "string", "description": "完整、独立的检索问题，写明公司、年份和指标。用这份年报的语言书写：英文年报用英文关键词"},
                        },
                        "required": ["document_id", "query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": "精确计算，并核对每个数字的来源。" + "；".join(f"{k}：{v}" for k, v in OPERATIONS.items()),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "operation": {"type": "string", "enum": list(OPERATIONS)},
                            "values": {"type": "array", "items": operand},
                        },
                        "required": ["operation", "values"],
                    },
                },
            },
        ]

    def remember_question(self, text: str) -> None:
        self.given_numbers.update(Decimal(n.replace(",", "")) for n in NUMBER.findall(text))
        self.question = text
        self.asked = {key for key, names in self.companies.items() if mentions(text, names)}
        self.only_asked = bool(self.asked) and not OTHERS.search(text)

    def unsearched_companies(self) -> list[str]:
        """问题点名了、却一次也没检索过的公司。同一家有多份年报时，查过一份就算。"""
        searched = {self.label(key) for key in self.passages}
        return sorted({self.label(key) for key in self.asked} - searched)

    def run(self, name: str, arguments: dict) -> dict:
        if name == "search_report":
            return self._search(arguments.get("document_id"), arguments.get("query"))
        if name == "calculate":
            return self._calculate(arguments.get("operation"), arguments.get("values"))
        raise ToolError(f"没有这个工具：{name}")

    def _search(self, document_id, query) -> dict:
        if document_id not in self.documents:
            raise ToolError(f"没有这份文档：{document_id}，可用：{'、'.join(self.documents)}")
        if not isinstance(query, str) or not query.strip():
            raise ToolError("query 不能为空")
        if self.only_asked and document_id not in self.asked:
            right = "、".join(f"{self.label(key)}（document_id：{key}）" for key in self.asked)
            raise ToolError(f"查错公司了：{document_id} 是{self.label(document_id)}的年报，问题问的是{right}。请改查对应的年报")
        found = self.search(document_id, query)
        stored = self.passages.setdefault(document_id, [])
        seen = {(c["page"], c["text"]) for c in stored}
        stored += [c for c in found if (c["page"], c["text"]) not in seen]
        output = {"company": self.label(document_id),
                  "passages": [{"source": c["source"], "page": c["page"], "text": c["text"]} for c in found]}
        year = self.report_years.get(document_id)
        if year and (future := sorted(y for y in years(self.question) if int(y) > year)):
            output["note"] = (f"这是 {year} 年年报，不含 {'、'.join(future)} 年的实际数据。"
                              f"除非原文明确写了 {'、'.join(future)} 年，否则应回答没有足够信息")
        return output

    def future_numbers(self, answer: str) -> list[str]:
        """问题问的是年报之后的年份，回答里的数字在原文中却和那一年无关。"""
        keys = self.asked or set(self.passages)
        known = [self.report_years[k] for k in keys if k in self.report_years]
        future = {y for y in years(self.question) if known and int(y) > max(known)}
        wrong = []
        for text, _, _, _ in quantities(answer) if future else []:
            number = to_decimal(NUMBER.search(text).group())
            near = [excerpt(c["text"], number) for c in self.contexts if has_number(c["text"], number)]
            if near and not any(y in part for y in future for part in near):
                wrong.append(text)
        return list(dict.fromkeys(wrong))

    def missing_quarters(self) -> set[int]:
        """问题问上半年或下半年时，计算里还缺哪几个季度。原文直接给了半年数的不算缺。"""
        needed = half_year(self.question)
        used = set()
        for item in self.calculations:
            for operand in item["operands"]:
                used |= quarters(operand["period"])
        return needed - used

    def _calculate(self, operation, values) -> dict:
        if not isinstance(values, list) or not all(isinstance(v, dict) for v in values):
            raise ToolError("values 的每一项都要写明 value、metric、period、basis 和来源页码")
        for value in values:
            if missing := [k for k in ("value", "metric", "period", "basis") if not str(value.get(k) or "").strip()]:
                raise ToolError(f"缺少字段：{'、'.join(missing)}")
            if value["basis"] not in BASES:
                raise ToolError(f"basis 只能是：{'、'.join(BASES)}")
        operands = [self._verify(value) for value in values]
        result = calculate(operation, [o["value"] for o in operands])
        self._check_consistency(operation, values)
        if operation in ("margin", "difference") and (problem := self._pair_problem(values)):
            raise ToolError(f"{problem}。公司整体的毛利率要用整体的营业收入和营业成本，可以检索“利润表 营业收入 营业成本”")

        # review：结果很可能有问题，用在回答里之前必须复查；notes：仅供参考
        review = [o.pop("review") for o in operands if "review" in o]
        notes = [o.pop("note") for o in operands if "note" in o]
        number = to_decimal(result["result"])
        attempt = (operation, tuple(o["value"] for o in operands))
        repeated, self.attempts = attempt in self.attempts, self.attempts | {attempt}
        if operation == "percentage" and number > 100 and repeated and not review:
            # 现金流可以大于利润：复查后得到同样的结果就可以用，不再反复提醒
            notes.append(f"已复查，结果相同，可以使用。{result['result']}% 超过 100%，说明前者大于后者，请直接给出结论")
        elif operation == "percentage" and not 0 <= number <= 100:
            review.append(f"占比 {result['result']}% 不在 0~100% 之间，请检查分子、分母的指标、年份和口径是否取错")

        output = {"operation": operation, "result": result["result"], "unit": result["unit"], "operands": operands}
        if "as_percent" in result:
            output["as_percent"] = result["as_percent"]
        if review:
            output["review"] = review
        if notes:
            output["notes"] = notes
        self.calculations.append(output)
        return output

    def _verify(self, value: dict) -> dict:
        """核对数字确实在所写的那一页，并附上前后原文。"""
        number, signed, _ = parse_value(value["value"])
        document_id, page = value.get("document_id"), value.get("page")
        operand = {k: value[k] for k in ("value", "metric", "period", "basis")}
        hits = [c for c in self.passages.get(document_id, []) if has_number(c["text"], number)]
        on_page = [c for c in hits if str(c["page"]) == str(page)]
        if not on_page:
            # 模型常给计算结果也填上页码；只要确实是之前算出来的，就按计算结果处理
            if earlier := self._earlier_result(number):
                return operand | self._as_operand(earlier, value["value"], signed)
            if document_id is None and page is None:
                if number in self.given_numbers:
                    return operand
                raise ToolError(f"{value['value']} 不是之前的计算结果，也不在问题里。请写明 document_id 和 page")
            if document_id not in self.documents:
                raise ToolError(f"{value['value']} 的 document_id 不对：{document_id}")
            pages = sorted({c["page"] for c in hits})
            hint = f"它出现在第 {'、'.join(map(str, pages))} 页，请核对后改正" if pages else "请先检索，并照抄原文数字"
            if not pages and (written := self._other_unit(document_id, page, number)):
                hint = f"原文写的是 {written}（表格以千或百万等为单位），请照抄 {written}，不要补零"
            raise ToolError(f"{document_id} 已检索到的第 {page} 页内容里没有 {value['value']}。{hint}")

        operand |= {"document_id": document_id, "page": on_page[0]["page"], "excerpt": excerpt(on_page[0]["text"], number)}
        texts = [c["text"] for c in on_page]
        if problem := self._meaning_problem(value, number, texts, document_id):
            key = (document_id, page, number, value["metric"], value["period"], value["basis"])
            if key not in self.warned:  # 第一次直接拒绝；坚持再用就放行，但会标出来
                self.warned.add(key)
                raise ToolError(problem)
            operand["review"] = problem
        missing_years = {y for y in years(value["period"]) if not any(y in text for text in texts)}
        if missing_years and not any(re.search(r"上年|上期|本期", text) for text in texts):
            operand["note"] = f"{value['value']} 所在片段没有出现 {'、'.join(sorted(missing_years))}，请确认年份，必要时重新检索"
        return operand

    def _meaning_problem(self, value: dict, number: Decimal, texts: list[str], document_id: str) -> str | None:
        """数字在这一页，但含义不对：口径、指标或期间。"""
        written, metric, period = value["value"], value["metric"], value["period"]
        name = self.label(document_id)
        wants_parent = value["basis"] == "母公司"
        if wants_parent and self.question and not re.search(r"母公司|\bparent\b", self.question, re.I):
            wants_parent = False  # 问题没问母公司，不能靠改写口径绕过检查
        if not wants_parent and all(self._in_parent_statement(text, number) for text in texts):
            return f"{written} 取自母公司报表，不是合并口径。请改用合并报表的数字，可以检索“{name} 合并报表 {metric}”"
        spots = [spot for text in texts for spot in places(text, number)]
        if problem := metric_problem(metric, spots, self.question):
            return f"{written} 的指标不对：{problem}。请检索“{name} {metric}”，或把 metric 改成原文的名称"
        if problem := period_problem(period, spots, self.report_years.get(document_id)):
            return f"{written} 的期间不对：{problem}。请改用对应期间的数字"
        if problem := question_problem(metric, self.question):
            return f"{written} 用错了指标：{problem}。请重新检索问题要的指标"
        return None

    def _pair_problem(self, values: list[dict]) -> str | None:
        """两个数字都有页码、一个是收入一个是成本时，核对是不是同一项业务。"""
        first, second = values[0], values[1]
        if first.get("document_id") != second.get("document_id") or "收入" not in first["metric"] or "成本" not in second["metric"]:
            return None
        spots = []
        for value in (first, second):
            number = parse_value(value["value"])[0]
            spots.append([spot for c in self.passages.get(value.get("document_id"), []) if str(c["page"]) == str(value.get("page"))
                          for spot in places(c["text"], number)])
        return pair_problem(*spots)

    def _other_unit(self, document_id: str, page, number: Decimal) -> str | None:
        """模型把“5,233（百万）”写成 5,233,000,000 时，找回原文写法。"""
        for scale in (10**3, 10**6, 10**9):
            for item in self.passages.get(document_id, []):
                if str(item["page"]) == str(page) and number >= scale * 10 and has_number(item["text"], number / scale):
                    return f"{number / scale:,}"
        return None

    def _earlier_result(self, number: Decimal) -> dict | None:
        return next((c for c in reversed(self.calculations) if abs(to_decimal(c["result"])) == number), None)

    @staticmethod
    def _as_operand(earlier: dict, written: str, signed: Decimal) -> dict:
        """沿用之前结果的正负号和单位，避免把“下降 12.13%”当成 +12.13 继续算。"""
        percent = "%" if earlier["unit"] in ("percent", "percentage_point") else ""
        if signed and (signed < 0) != (to_decimal(earlier["result"]) < 0):
            raise ToolError(f"{written} 的正负号不对，之前的计算结果是 {earlier['result']}{percent}")
        operand = {"value": earlier["result"] + percent, "from": f"之前的 {earlier['operation']} 计算结果"}
        if earlier.get("review"):
            operand["review"] = f"{written} 来自一个需要复查的计算结果"
        return operand

    def unsupported_numbers(self, answer: str) -> list[str]:
        """回答里既不在原文、也不在问题里、又不是 calculate 算出来的数字，多半是心算或编的。

        允许四舍五入和换单位（原文可能以千、百万、亿为单位），所以是偏宽松的检查。
        """
        known = {to_decimal(n) for c in self.contexts for n in NUMBER.findall(c["text"])} | self.given_numbers
        for item in self.calculations:
            result = abs(to_decimal(item["result"]))
            known |= {result, result * 100} if item["unit"] == "ratio" else {result}
        missing = []
        for text, number, kind, step in quantities(answer):
            scales = (1,) if kind == "percent" else (1, 10**3, 10**4, 10**6, 10**8, 10**9, 10**12)
            if not any(abs(k * scale - number) < step for k in known for scale in scales):
                missing.append(text)
        return list(dict.fromkeys(missing))

    @staticmethod
    def _in_parent_statement(text: str, number: Decimal) -> bool:
        start = next(m.start() for m in NUMBER.finditer(text) if Decimal(m.group().replace(",", "")) == number)
        titles = STATEMENT.findall(text[:start])
        return bool(titles) and titles[-1] == "母公司"  # 一个片段可能跨两张报表，以最近的为准

    @staticmethod
    def _check_consistency(operation: str, values: list[dict]) -> None:
        if {"合并", "母公司"} <= {v["basis"] for v in values}:
            raise ToolError("合并口径和母公司口径不能放在一起计算")
        if operation == "percentage":
            first, second = (years(v["period"]) for v in values)
            if first and second and first != second:
                raise ToolError("占比的分子和分母必须是同一年")
        if operation == "growth_rate" and values[0]["period"] == values[1]["period"]:
            raise ToolError("增长率需要两个不同的期间")
