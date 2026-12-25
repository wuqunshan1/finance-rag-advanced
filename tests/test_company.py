"""认公司名称、拦住查错公司的离线测试。"""
import unittest

from backend.agent import FinanceAgent
from backend.company import company_names, mentions
from backend.tools import Toolbox, ToolError
from tests.test_agent import ScriptedClient, search

DOCS = {"doc_a": "a_2025.pdf", "doc_b": "b_2025.pdf", "doc_c": "c_2025.pdf"}
COMPANIES = {"doc_a": ["恒生电子", "Hundsun"], "doc_b": ["同花顺"], "doc_c": ["PayPal"]}


def box(companies=COMPANIES, documents=DOCS):
    return Toolbox(documents, lambda key, query: [{"source": documents[key], "page": 1, "text": f"{key} 净利润 5"}], companies)


def allowed(question, **kw):
    toolbox, found = box(**kw), set()
    toolbox.remember_question(question)
    for key in toolbox.documents:
        try:
            toolbox.run("search_report", {"document_id": key, "query": "净利润"})
            found.add(key[-1])
        except ToolError:
            pass
    return "".join(sorted(found))


class Names(unittest.TestCase):
    def test_chinese_report(self):
        names = company_names(["目录", "公司的中文名称 \n甲乙信息股份有限公司 \n公司的中文简称 \n甲乙 \n公司的外文名称（如有） \nJiayi Tech Co.,Ltd. \n"])
        self.assertEqual(names[0], "甲乙")
        self.assertTrue({"甲乙信息股份有限公司", "Jiayi Tech"} <= set(names))

    def test_us_report(self):
        names = company_names(["001-36859 \n \nACME HOLDINGS, INC. \n(Exact Name of Registrant as Specified in Its Charter)"])
        self.assertEqual(names[0], "ACME")
        self.assertTrue(mentions("What was Acme's revenue?", names))
        self.assertFalse(mentions("acmeology", names))

    def test_unknown(self):
        self.assertEqual(company_names(["Nova Payments annual report", ""]), [])


class WrongCompany(unittest.TestCase):
    def test_only_the_named_company_can_be_searched(self):
        for question, expected in [
            ("同花顺 2025 年的净利润是多少？", "b"),
            ("恒生电子和同花顺谁的净利润更高？", "ab"),
            ("Which company earned more, PayPal or Hundsun?", "abc"),  # 问法宽泛就不限制
            ("What was PayPal's restructuring and other expense?", "c"),
            ("恒生电子的其他收益是多少？", "a"),
            ("同花顺比其他公司赚得多吗？", "abc"),
            ("净利润最高的是谁？", "abc"),
            ("那另一家呢？", "abc"),
        ]:
            self.assertEqual(allowed(question), expected, question)

    def test_unknown_companies_do_not_block(self):
        self.assertEqual(allowed("同花顺的净利润？", companies=None), "abc")

    def test_two_reports_of_one_company(self):
        toolbox = box({"doc_a": ["同花顺"], "doc_b": ["同花顺"], "doc_c": ["PayPal"]})
        toolbox.remember_question("同花顺的净利润？")
        toolbox.run("search_report", {"document_id": "doc_b", "query": "净利润"})
        self.assertEqual(toolbox.unsearched_companies(), [])

    def test_agent_is_told_and_recovers(self):
        client = ScriptedClient([search("doc_a", "同花顺 净利润")], [search("doc_b", "净利润")], "同花顺净利润为 5。\n引用：第 1 页")
        out = FinanceAgent(box(), client).ask("同花顺的净利润是多少？")
        self.assertIn("同花顺（document_id：doc_b）", out["steps"][0]["output"]["error"])
        self.assertEqual(({c["source"] for c in out["contexts"]}, out["issues"]), ({"b_2025.pdf"}, []))
        self.assertIn("doc_b：同花顺的年报", client.requests[0]["messages"][0]["content"])
        self.assertIn("doc_b 是 同花顺", str(client.requests[0]["tools"]))

    def test_missing_company_is_sent_back(self):
        client = ScriptedClient([search("doc_a")], "恒生电子是 5。\n引用：第 1 页", [search("doc_b")], "都是 5。\n引用：第 1 页")
        out = FinanceAgent(box(), client).ask("恒生电子和同花顺的净利润？")
        self.assertIn("问题问到同花顺，但还没有检索它的年报", client.requests[2]["messages"][-1]["content"])
        self.assertEqual(out["issues"], [])


if __name__ == "__main__":
    unittest.main()
