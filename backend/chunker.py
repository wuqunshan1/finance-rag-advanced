"""按行切片：不切断表格的行；从表格中间开始的片段，开头补上表头。

PDF 提取出的表格通常一个单元格占一行，所以先把数字单元格拼回所属的行，再切片。
"""
import re
from collections import Counter
from dataclasses import dataclass

CELL = re.compile(r"[$¥￥]?\s*[(（]?\s*[-−]?\s*[$¥￥]?\s*(?:\d[\d,]*(?:\.\d+)?|[—–-])\s*[)）]?\s*%?|[$¥￥]|\*\*|不适用")
CELLS_LINE = re.compile(rf"(?:(?:{CELL.pattern})\s*)+")
AMOUNT = r"[$¥￥]?\s*[(（]?[-−]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d+%)[)）]?%?"
LABELLED_LINE = re.compile(rf"(.{{0,60}}?[^\d,.\s(（$¥￥-])\s*((?:{AMOUNT}\s*)+)")
YEAR = re.compile(r"(?:19|20)\d{2}")
PERIOD = re.compile(r"(?:19|20)\d{2}|本期|上期|上年|本年|期末|期初|本报告期")

MAX_HEADER = 240
HEADER_LOOKBACK = 14  # 表头最多向前找多少行
MAX_GAP = 3  # 表格内部允许连续几行没有数字，例如“分产品”“Less (add):”
MAX_BLANK_ROWS = 15  # 同一张表里最多连续多少行没有数字
HEADING = re.compile(r"\d+、|[(（]\d+[)）]|Note \d|Item \d|[(（][一二三四五六七八九十]+[)）]\s*\S*(?:情况|说明)")
REPORT_TITLE = re.compile(r".*(?:年度报告|Annual Report).*")  # 页眉页脚
SUBTITLE = re.compile(r"[：:]$|^[一二三四五六七八九十]+、")
TABLE_NOTE = "（接上表，表头：{}）"


@dataclass
class Row:
    text: str
    is_data: bool = False  # 含有年份以外的数字单元格
    header: str = ""  # 所在表格的表头；不在表格里则为空
    header_at: int = -1  # 表头在本页第几行；-1 表示在上一页
    cells: int = 0


@dataclass
class _Table:
    header: str = ""
    header_at: int = -1
    columns: int = 0


def normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def to_rows(text: str) -> list[Row]:
    rows: list[Row] = []
    for line in normalize_text(text).split("\n"):
        if rows and CELLS_LINE.fullmatch(line):
            rows[-1].text += " " + line
            values = _values(line)
            rows[-1].cells += len(values)
            rows[-1].is_data |= any(not YEAR.fullmatch(v) for v in values)
            continue
        match = LABELLED_LINE.fullmatch(line)
        row = Row(line)
        if match:
            row.is_data, row.cells = True, len(re.findall(AMOUNT, match.group(2)))
        rows.append(row)
    for row in rows:
        if REPORT_TITLE.match(row.text) and row.cells < 2:
            row.is_data = False  # 页眉加页码，不是数据
    return rows


def _values(line: str) -> list[str]:
    return re.findall(r"\d[\d,]*(?:\.\d+)?|[—–]|不适用", line)


def _mark_tables(rows: list[Row], table: _Table) -> _Table:
    """给表格里的每一行标上表头；table 是上一页末尾的表，返回本页末尾的表。"""
    i = after = 0
    while i < len(rows):
        if not rows[i].is_data:
            i += 1
            continue
        last = _table_end(rows, i)
        counts = Counter(row.cells for row in rows[i : last + 1] if row.is_data and row.cells >= 2)
        if counts:
            columns = counts.most_common(1)[0][0]
            header, header_at = _find_header(rows, i)
            if not header and columns == table.columns and not _is_break(rows[after:i]):
                header, header_at = table.header, table.header_at  # 同一张表的后半部分，包括跨页的情况
            for row in rows[i : last + 1]:
                row.header, row.header_at = header, header_at
            table = _Table(header, header_at, columns)
            after = last + 1
        i = last + 1
    return _Table() if _is_break(rows[after:]) else _Table(table.header, -1, table.columns)


def _table_end(rows: list[Row], start: int) -> int:
    end = last = start
    while end + 1 < len(rows) and end - last < MAX_GAP:
        end += 1
        if rows[end].is_data:
            last = end
        elif PERIOD.search(rows[end].text):
            break  # 出现新的期间，说明是另一张表的表头
    return last


def _is_break(rows: list[Row]) -> bool:
    """两段数字之间出现正文、新标题或新的期间，就不是同一张表。"""
    return len(rows) > MAX_BLANK_ROWS or any(
        len(row.text) > 40 or HEADING.match(row.text) or PERIOD.search(REPORT_TITLE.sub("", row.text)) for row in rows
    )


def _find_header(rows: list[Row], start: int) -> tuple[str, int]:
    """从表格第一行往前找带期间的表头，返回（表头文字，所在行）。"""
    first = start
    for j in range(start - 1, max(-1, start - 1 - HEADER_LOOKBACK), -1):
        if rows[j].is_data or len(rows[j].text) > 60 or REPORT_TITLE.match(rows[j].text):
            break
        first = j
    end = start
    while end > first and SUBTITLE.search(rows[end - 1].text):
        end -= 1  # “流动资产：”只管下面几行，不属于整张表的表头
    marks = [j for j in range(first, end) if PERIOD.search(rows[j].text)]
    if not marks:
        return "", -1
    begin = max(first, marks[0] - 3)  # 期间前面的几行通常是表名和单位
    return " ".join(row.text for row in rows[begin:end])[-MAX_HEADER:], begin


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[dict]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[dict] = []
    table = _Table()
    for page in pages:
        rows = [piece for row in to_rows(page["text"]) for piece in _split_long(row, chunk_size - overlap)]
        table = _mark_tables(rows, table)
        for text in _pack(rows, chunk_size, overlap):
            chunks.append(
                {
                    "id": f'{page["source"]}-p{page["page"]}-{len(chunks)}',
                    "text": text,
                    "page": page["page"],
                    "source": page["source"],
                }
            )
    return chunks


def _pack(rows: list[Row], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(rows):
        end = _fill(rows, start, size)
        prefix = _missing_header(rows, start, end)
        if prefix:
            end = _fill(rows, start, size - len(prefix))
        chunks.append(prefix + "\n".join(row.text for row in rows[start:end]))
        if end == len(rows):
            break
        # 重叠部分也按整行取，至少 overlap 个字
        back, carried = end, 0
        while back - 1 > start and carried < overlap:
            back -= 1
            carried += len(rows[back].text) + 1
        start = back
    return chunks


def _fill(rows: list[Row], start: int, size: int) -> int:
    length, end = 0, start
    while end < len(rows) and (end == start or length + len(rows[end].text) + 1 <= size):
        length += len(rows[end].text) + 1
        end += 1
    return end


def _missing_header(rows: list[Row], start: int, end: int) -> str:
    """片段里第一张表的表头如果不在片段内，就返回要补在开头的表头。"""
    row = next((row for row in rows[start:end] if row.header), None)
    return TABLE_NOTE.format(row.header) + "\n" if row and row.header_at < start else ""


def _split_long(row: Row, size: int) -> list[Row]:
    if len(row.text) <= size:
        return [row]
    return [Row(row.text[i : i + size], row.is_data, cells=row.cells) for i in range(0, len(row.text), size)]
