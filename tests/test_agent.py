"""工具和调用循环的离线测试：模型是按剧本回答的假客户端，不联网、不需要密钥。"""
import copy
import json
import unittest
from decimal import Decimal
from types import SimpleNamespace as NS
from unittest import mock

from fastapi.testclient import TestClient

from backend import main
from backend.agent import FinanceAgent
from backend.answer_text import cited_pages, language
from backend.bm25 import BM25Index
from backend.chunker import chunk_pages
from backend.config import PDF_DIR
from backend.pdf_loader import load_pdf_pages
from backend.tools import Toolbox, ToolError, calculate

DOCS = {"doc_a": "甲公司.pdf", "doc_b": "乙公司.pdf"}
PASSAGES = {
    "doc_a": [{"source": "甲公司.pdf", "page": 70, "text": "4、母公司利润表 2025 年度 2024 年度 营业收入 177.00"},
              {"source": "甲公司.pdf", "page": 6, "text": "2025年 2024年 营业收入 1,200.00 1,000.00 净利润 300.00"}],
    "doc_b": [{"source": "乙公司.pdf", "page": 9, "text": "营业收入 57.83 亿元，毛利率 78.43%，上年 73.19%"}],
}


def call(tool, **arguments):
    return NS(id=f"call_{tool}", function=NS(name=tool, arguments=json.dumps(arguments, ensure_ascii=False)))


def search(document_id="doc_a", query="营业收入"):
    return call("search_report", document_id=document_id, query=query)


def num(value, page=6, period="2025年", basis="合并", metric="营业收入", document_id="doc_a"):
    source = {} if page is None else {"document_id": document_id, "page": page}
    return {"value": value, "metric": metric, "period": period, "basis": basis, **source}


def calc(operation, *values):
    return call("calculate", operation=operation, values=list(values))


GROWTH = calc("growth_rate", num("1,200.00"), num("1,000.00", period="2024年"))


class ScriptedClient:
    """按顺序返回预设消息；字符串是回答，列表是工具调用。"""

    def __init__(self, *script):
        self.script, self.requests = list(script), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **request):
        self.requests.append(copy.deepcopy(request))
        item = self.script.pop(0)
        text, calls = (item, None) if isinstance(item, str) else (None, item)
        return NS(choices=[NS(message=NS(content=text, tool_calls=calls))])


def run(*script, question="增长率是多少？", history=None, **kw):
    client = ScriptedClient(*script)
    toolbox = Toolbox(DOCS, lambda document_id, query: PASSAGES[document_id])
    return FinanceAgent(toolbox, client, **kw).ask(question, history), client


class Calculate(unittest.TestCase):
    def test_operations(self):
        for operation, values, result, unit in [
            ("growth_rate", ["1,200", "1,000"], "20.00", "percent"),
            ("growth_rate", ["50", "-100"], "150.00", "percent"),
            ("percentage", ["1,231,182,835.03", "5,782,928,939.92"], "21.29", "percent"),
            ("difference", ["78.43%", "73.19%"], "5.24", "percentage_point"),
            ("difference", ["$1.79 trillion", "1.68 trillion"], "110,000,000,000.00", "amount"),
            ("divide", ["57.83 亿元", "10,276 人"], "562,767.61", "ratio"),
            ("sum", ["0.1", "0.2", "0.3"], "0.60", "amount"),
            ("divide", ["1", "3"], "0.3333", "ratio"),
            ("margin", ["200", "50"], "75.00", "percent"),
        ]:
            got = calculate(operation, values)
            self.assertEqual((got["result"], got["unit"]), (result, unit), operation)

    def test_bad_input(self):
        for operation, values in [("power", ["1", "2"]), ("divide", ["1", "0"]), ("divide", ["1"]), ("sum", "12"),
                                  ("difference", ["5%", "3"]), ("sum", ["1", "abc"]), ("sum", None)]:
            with self.assertRaises(ToolError, msg=(operation, values)):
                calculate(operation, values)


class Agent(unittest.TestCase):
    def test_search_calculate_answer(self):
        out, client = run([search()], [GROWTH], "增长 20.00%。\n引用：甲公司.pdf 第 6 页")
        self.assertEqual([s["tool"] for s in out["steps"]], ["search_report", "calculate"])
        self.assertEqual((out["steps"][1]["output"]["result"], out["issues"]), ("20.00", []))
        self.assertEqual([r["tool_choice"] if isinstance(r["tool_choice"], str) else "search"
                          for r in client.requests], ["search", "auto", "auto"])
        reply = client.requests[2]["messages"][-1]
        self.assertEqual((reply["role"], json.loads(reply["content"])["result"]), ("tool", "20.00"))

    def test_two_companies_in_one_step(self):
        out, client = run([search("doc_a"), search("doc_b")], "两家……\n引用：甲公司.pdf 第 6 页；乙公司.pdf 第 9 页")
        self.assertEqual({c["source"] for c in out["contexts"]}, set(DOCS.values()))
        self.assertEqual([m["role"] for m in client.requests[1]["messages"][-3:]], ["assistant", "tool", "tool"])

    def test_calculation_can_use_earlier_result(self):
        out, _ = run([search()], [calc("difference", num("1,200.00"), num("1,000.00", period="2024年"))],
                     [calc("percentage", num("200.00", page=None), num("1,200.00"))], "16.67%\n引用：第 6 页")
        self.assertEqual((out["steps"][2]["output"]["result"], out["issues"]), ("16.67", []))

    def test_tool_errors_go_back_to_model(self):
        broken = NS(id="x", function=NS(name="calculate", arguments="{oops"))
        out, _ = run([search("doc_zzz")], [broken], [call("delete_everything")], [call("calculate")], "没有足够信息")
        self.assertTrue(all("error" in s["output"] for s in out["steps"]))
        self.assertEqual(len(out["steps"]), 4)

    def test_wrong_page_gets_one_correction(self):
        out, client = run([search()], "引用：第 30 页", "引用：第 6 页")
        self.assertEqual((out["answer"], out["issues"]), ("引用：第 6 页", []))
        self.assertIn("第 30 页", client.requests[2]["messages"][-1]["content"])
        out, client = run([search()], "引用：第 30 页", "引用：第 31 页")
        self.assertEqual((out["issues"], len(client.requests)), (["第 31 页不在检索结果里"], 3))

    def test_must_cite_page_used_in_calculation(self):
        # 第 70 页检索到过，但计算用的数字在第 6 页
        out, client = run([search()], [GROWTH], "增长 20%。引用：第 70 页", "增长 20%。引用：第 6 页")
        self.assertIn("第 6 页，但没有引用", client.requests[3]["messages"][-1]["content"])
        self.assertEqual(out["issues"], [])

    def test_stops_at_step_limit(self):
        out, client = run([search()], [search()], "文档中没有足够信息", max_steps=3)
        self.assertEqual((len(client.requests), client.requests[-1]["tool_choice"]), (3, "none"))
        self.assertEqual(len(out["contexts"]), 2)  # 重复检索不重复记录

    def test_history_is_context_but_not_evidence(self):
        history = [{"question": "上一问", "answer": "收入是 888 元"}]
        out, client = run([search()], [calc("sum", num("888", page=None), num("300.00"))], "无", history=history)
        self.assertEqual(client.requests[0]["messages"][1]["content"], "上一问")
        self.assertIn("888", out["steps"][1]["output"]["error"])

    def test_search_failure_is_not_hidden(self):
        def fail(*_):
            raise ConnectionError("down")
        with self.assertRaises(ConnectionError):
            FinanceAgent(Toolbox(DOCS, fail), ScriptedClient([search()])).ask("q")


class SourceChecks(unittest.TestCase):
    def setUp(self):
        self.box = Toolbox(DOCS, lambda document_id, query: PASSAGES[document_id])
        for document_id in DOCS:
            self.box.run("search_report", {"document_id": document_id, "query": "q"})

    def calculate(self, operation, *values):
        return self.box.run("calculate", {"operation": operation, "values": list(values)})

    def error(self, operation, *values):
        with self.assertRaises(ToolError) as caught:
            self.calculate(operation, *values)
        return str(caught.exception)

    def test_wrong_page_is_rejected_with_the_right_one(self):
        self.assertIn("第 6 页", self.error("divide", num("1,200.00", page=70), num("300.00")))
        self.assertIn("请先检索", self.error("divide", num("999"), num("300.00")))
        # 数字在另一份文档里也不算
        self.assertIn("请先检索", self.error("divide", num("1,200.00", page=9, document_id="doc_b"), num("300.00")))

    def test_missing_fields_and_plain_strings(self):
        self.assertIn("period", self.error("divide", num("300.00", period=""), num("1,200.00")))
        self.assertIn("basis", self.error("divide", num("300.00", basis="不清楚"), num("1,200.00")))
        self.assertIn("每一项", self.error("divide", "300.00", "1,200.00"))
        self.assertIn("document_id", self.error("divide", num("300.00", document_id="x"), num("1,200.00")))

    def test_period_and_basis_must_match(self):
        self.assertIn("同一年", self.error("percentage", num("300.00"), num("1,000.00", period="2024年")))
        self.assertIn("两个不同", self.error("growth_rate", num("1,200.00"), num("1,000.00")))
        self.assertIn("口径", self.error("percentage", num("300.00"), num("177.00", page=70, basis="母公司")))

    def test_parent_company_number_is_flagged(self):
        # 第一次拒绝；坚持再用就放行，但会标出来
        self.assertIn("母公司报表", self.error("percentage", num("177.00", page=70), num("1,200.00")))
        out = self.calculate("percentage", num("177.00", page=70), num("1,200.00"))
        self.assertIn("母公司报表", out["review"][0])
        self.assertNotIn("review", self.calculate("percentage", num("300.00"), num("1,200.00")))

    def test_nearest_statement_title_decides(self):
        text = "母公司资产负债表 9,999.00 合并利润表 营业收入 500.00"
        self.assertFalse(Toolbox._in_parent_statement(text, Decimal("500.00")))
        self.assertTrue(Toolbox._in_parent_statement(text, Decimal("9999.00")))

    def test_impossible_share_is_flagged_and_inherited(self):
        out = self.calculate("percentage", num("1,200.00"), num("300.00"))
        self.assertIn("400.00%", out["review"][0])
        self.assertIn("review", self.calculate("difference", num("400.00%", page=None), num("78.43%", 9, document_id="doc_b")))

    def test_unconfirmed_year_adds_note(self):
        out = self.calculate("difference", num("78.43%", 9, document_id="doc_b"), num("73.19%", 9, "2023年", document_id="doc_b"))
        self.assertNotIn("notes", out)  # 片段里有“上年”，可以判断
        self.assertIn("2030", self.box._verify(num("300.00", period="2030年"))["note"])
        self.assertIn("净利润", self.box._verify(num("300.00"))["excerpt"])

    def test_agent_must_review_before_answering(self):
        bad = calc("percentage", num("1,200.00"), num("300.00"))
        good = calc("percentage", num("300.00"), num("1,200.00"))
        out, client = run([search()], [bad], "占 400.00%。引用：第 6 页", [good], "占 25.00%。引用：第 6 页")
        self.assertIn("不在 0~100%", client.requests[3]["messages"][-1]["content"])
        self.assertEqual((out["answer"], out["issues"]), ("占 25.00%。引用：第 6 页", []))
        out, _ = run([search()], [bad], "占 400%。引用：第 6 页", "占 400%。引用：第 6 页")
        self.assertIn("400.00%", out["issues"][0])  # 坚持不改，也会在结果里标出来


class EarlierResults(unittest.TestCase):
    setUp, calculate, error = SourceChecks.setUp, SourceChecks.calculate, SourceChecks.error

    def test_result_with_a_page_is_still_accepted(self):
        self.calculate("percentage", num("300.00"), num("1,200.00"))  # 25.00%
        out = self.calculate("difference", num("78.43%", 9, document_id="doc_b"), num("25.00", page=6))
        self.assertEqual((out["result"], out["unit"]), ("53.43", "percentage_point"))
        self.assertEqual((out["operands"][1]["value"], "page" in out["operands"][1]), ("25.00%", False))

    def test_negative_result_keeps_its_sign(self):
        self.calculate("growth_rate", num("1,000.00", period="2024年"), num("1,200.00"))  # -16.67%
        self.assertIn("-16.67%", self.error("difference", num("78.43%", 9, document_id="doc_b"), num("16.67%", page=None)))
        out = self.calculate("difference", num("78.43%", 9, document_id="doc_b"), num("-16.67%", page=None))
        self.assertEqual(out["result"], "95.10")

    def test_unsupported_numbers(self):
        self.calculate("percentage", num("300.00"), num("1,200.00"))
        for answer, expected in [
            ("占 25.00%，营业收入 1,200 元，毛利率 78.43%。", []),
            ("乙公司收入 57.83 亿元，即 5,783 百万元。", []),
            ("甲公司占 25%，比乙公司低 53.43 个百分点。", ["53.43%"]),
            ("1. 2025 年 12 月 31 日\n2. 第四季度，前 5 名\n引用：甲公司_2025.pdf 第 6 页", []),
            ("净利润 999 元。引用：第 6、9 页", ["999"]),
            ("约 1,000 元，约 78%；约 60%；约 3,000 元", ["60%", "3,000"]),
        ]:
            self.assertEqual(self.box.unsupported_numbers(answer), expected, answer)

    def test_mental_arithmetic_is_sent_back(self):
        share = calc("percentage", num("300.00"), num("1,200.00"))
        diff = calc("difference", num("78.43%", 9, document_id="doc_b"), num("25.00", page=6))
        wrong = "低 53.43 个百分点。引用：甲公司.pdf 第 6 页；乙公司.pdf 第 9 页"
        out, client = run([search()], [search("doc_b")], [share], wrong, [diff], wrong)
        self.assertIn("53.43%", client.requests[4]["messages"][-1]["content"])
        self.assertEqual(out["issues"], [])


class Language(unittest.TestCase):
    QUESTION = "What was the revenue growth rate in 2025?"

    def test_english_question_needs_english_answer(self):
        good = "Revenue grew 20.00% in 2025.\nCitations: a.pdf page 6"
        out, client = run([search()], [GROWTH], "增长 20.00%。引用：第 6 页", good, question=self.QUESTION)
        self.assertIn("answer in English", client.requests[3]["messages"][-1]["content"])
        self.assertIn("Citations:", client.requests[0]["messages"][0]["content"])
        self.assertEqual((out["answer"], out["issues"]), (good, []))

    def test_no_answer_uses_the_same_language(self):
        out, _ = run([search()], "", question=self.QUESTION)
        self.assertEqual((out["answer"], out["issues"]), ("The reports do not contain enough information", []))

    def test_page_formats(self):
        for text in ["第 6 页和第 9 页", "第 6、9 页", "pages 6 and 9", "p. 6, page 9"]:
            self.assertEqual(cited_pages(text), {6, 9}, text)
        self.assertIsNone(language("PayPal 2025?"))
        self.assertEqual(language("PayPal 2025 年来自中国的收入是多少？"), "zh")


class Api(unittest.TestCase):
    def post(self, body, *script):
        client = ScriptedClient(*script)
        with mock.patch.object(main, "list_indexes", return_value=list(DOCS)), \
                mock.patch.object(main, "load_chunks", side_effect=PASSAGES.get), \
                mock.patch.object(main, "hybrid_retrieve", side_effect=lambda name, q, **kw: PASSAGES[name]), \
                mock.patch("backend.agent.OpenAI", return_value=client):
            return TestClient(main.app).post("/agent/ask", json=body), client

    def test_endpoint(self):
        response, client = self.post({"question": "收入？"}, [search()], "1,200\n引用：第 6 页")
        self.assertEqual((response.status_code, len(response.json()["steps"])), (200, 1))
        self.assertIn("乙公司.pdf", client.requests[0]["messages"][0]["content"])

    def test_scope_and_missing_document(self):
        _, client = self.post({"question": "q", "collection_names": ["doc_a"]}, [search()], "无")
        self.assertNotIn("乙公司.pdf", client.requests[0]["messages"][0]["content"])
        self.assertEqual(self.post({"question": "q", "collection_names": ["nope"]})[0].status_code, 404)


REPORTS = {k: f"{k}_2025_annual_report.pdf" for k in ("hundsun", "hithink")}


@unittest.skipUnless(all((PDF_DIR / f).exists() for f in REPORTS.values()), "没有年报 PDF")
class RealReports(unittest.TestCase):
    """真实年报 + BM25 检索，只有模型的决定是预设的。"""

    def test_compare_revenue_growth_across_companies(self):
        index = {k: BM25Index(chunk_pages(load_pdf_pages(PDF_DIR / f))) for k, f in REPORTS.items()}
        toolbox = Toolbox(REPORTS, lambda document_id, query: index[document_id].search(query, 5))
        a, b = dict(page=14, document_id="hundsun"), dict(page=17, document_id="hithink")
        client = ScriptedClient(
            [search("hundsun", "营业收入 营业成本 销售费用 变动比例 上年同期数"),
             search("hithink", "营业收入合计 营业收入构成 同比增减")],
            [calc("growth_rate", num("5,782,928,939.92", **a), num("6,581,075,306.06", period="2024年", **a)),
             calc("growth_rate", num("6,028,985,966.48", **b), num("4,186,794,650.06", period="2024年", **b))],
            "恒生电子下降 12.13%，同花顺增长 44.00%。\n引用：hundsun 第 14 页；hithink 第 17 页")
        out = FinanceAgent(toolbox, client).ask("两家公司 2025 年营业收入增速谁更高？")
        # 年报自己披露的同比是 -12.13% 和 44.00%
        self.assertEqual([s["output"].get("result", s["output"]) for s in out["steps"][2:]], ["-12.13", "44.00"])
        self.assertEqual(out["issues"], [])


if __name__ == "__main__":
    unittest.main()
