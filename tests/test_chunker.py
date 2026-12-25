import re
import unittest

from backend.chunker import chunk_pages, to_rows
from backend.config import PDF_DIR
from backend.pdf_loader import load_pdf_pages


def page(text, number=1):
    return {"page": number, "source": "a.pdf", "text": text}


HEADER = "3、合并利润表\n单位：元\n项目\n2025 年度\n2024 年度\n"


def table(n, first=1):
    return "".join(f"项目{chr(0x4E00 + i)}\n{i},100.00\n{i},200.00\n" for i in range(first, first + n))


class Chunker(unittest.TestCase):
    def test_cells_join_their_row(self):
        rows = to_rows("Year Ended December 31,\n2025\n2024\nNet revenues\n$ 33,172\n$\n31,797\nLess (add):\nLoss\n(84)\n—")
        self.assertEqual([r.text for r in rows], ["Year Ended December 31, 2025 2024", "Net revenues $ 33,172 $ 31,797",
                                                  "Less (add):", "Loss (84) —"])
        self.assertEqual([r.is_data for r in rows], [False, True, False, True])  # 年份是表头，不是数据

    def test_rows_stay_whole_and_header_is_repeated(self):
        chunks = [c["text"] for c in chunk_pages([page(HEADER + table(40))], 300, 60)]
        self.assertGreater(len(chunks), 3)
        for text in chunks:
            self.assertLessEqual(len(text), 300)
            self.assertIn("2025 年度 2024 年度" if text is not chunks[0] else "2025 年度", text)
            for line in text.splitlines():
                if re.match("项目[\u4e00-\u9fff] ", line):
                    self.assertEqual(len(re.findall(r"\d,\d00\.00", line)), 2, line)

    def test_table_continues_on_next_page(self):
        pages = [page(HEADER + table(9)), page("某公司2025 年年度报告全文\n2\n" + table(9, 5), 2)]
        self.assertIn("合并利润表", chunk_pages(pages)[-1]["text"])
        # 下一页先有正文或新标题，就不是同一张表
        for text in ("4、其他说明\n", "这是一段和上一页表格没有关系的正文，说明公司今年的经营情况以及未来的主要发展方向和计划安排。\n"):
            self.assertNotIn("合并利润表", chunk_pages([pages[0], page(text + table(9, 5), 2)])[-1]["text"], text)

    def test_different_column_count_is_a_new_table(self):
        other = "".join(f"指标{i}\n1,{i}00.00\n1,000.00\n5.00%\n" for i in range(5))
        self.assertNotIn("合并利润表", chunk_pages([page(HEADER + table(9)), page(other, 2)])[-1]["text"])

    def test_plain_text_overlaps_and_long_line_is_split(self):
        lines = [f"第{i}句话，" + "内容" * 20 for i in range(30)]
        chunks = [c["text"] for c in chunk_pages([page("\n".join(lines))], 400, 100)]
        self.assertTrue(all(b.splitlines()[0] in a for a, b in zip(chunks, chunks[1:])))
        self.assertNotIn("接上表", "".join(chunks))
        self.assertTrue(all(len(c["text"]) <= 400 for c in chunk_pages([page("长" * 2000)], 400, 100)))
        self.assertEqual(chunk_pages([]), [])
        with self.assertRaises(ValueError):
            chunk_pages([], 100, 100)

    @unittest.skipUnless((PDF_DIR / "paypal_2025_annual_report.pdf").exists(), "没有年报 PDF")
    def test_paypal_segment_table(self):
        pages = [p for p in load_pdf_pages(PDF_DIR / "paypal_2025_annual_report.pdf") if p["page"] == 273]
        chunk = next(c["text"] for c in chunk_pages(pages) if "Technology and development(1) 3,103 2,979 2,973" in c["text"])
        self.assertIn("2025 2024 2023", chunk)
        self.assertIn("Net revenues $ 33,172 $ 31,797 $ 29,771", chunk)


if __name__ == "__main__":
    unittest.main()
