"""指标和期间检查的离线测试。文字是仿照年报格式写的，数字是编的。"""
import unittest
from decimal import Decimal

from backend.agent import FinanceAgent
from backend.source_check import half_year, metric_problem, pair_problem, period_problem, places, question_problem, report_year
from backend.tools import Toolbox, ToolError
from tests.test_agent import ScriptedClient, calc, num, search

ANNUAL = """主要会计数据
2025年
2024年
本期比上年同期增减(%)
营业收入 9,000.00 8,000.00 12.50
归属于上市公司股东
的净利润 700.00 600.00 16.67
归属于上市公司股东
的扣除非经常性损益的净利润 500.00 400.00 25.00
五、净利润（净亏损以“－”号填列） 750.00 640.00
其中：应收账款 七、5 333.00 222.00
流动负债合计 1,100.00 1,000.00
负债合计 1,500.00 1,300.00"""
QUARTERLY = """2025 年度 2024 年度
第一季度
第二季度
第三季度
第四季度
第一季度
第二季度
第三季度
第四季度
营业收入 11.00 12.00 13.00 14.00 21.00 22.00 23.00 24.00"""


def spots(text, number):
    return places(text, Decimal(number))


class Metric(unittest.TestCase):
    def test_row_label(self):
        for metric, number, wrong in [
            ("归属于母公司股东的净利润", "750", True), ("归母净利润", "700", False), ("净利润", "750", False),
            ("净利润", "500", True), ("归母净利润", "500", True), ("扣非归母净利润", "500", False), ("营业收入", "9000", False),
        ]:
            self.assertEqual(metric_problem(metric, spots(ANNUAL, number)) is not None, wrong, (metric, number))

    def test_people(self):
        text = "研发费用总计21.80 亿元。公司产\n品技术人员为6953 人，占比67.66%。\n公司研发人员的数量 5,463"
        self.assertIn("技术人员", metric_problem("研发人员人数", spots(text, "6953")))
        self.assertIsNone(metric_problem("研发人员人数", spots(text, "5463")))
        self.assertIsNone(metric_problem("产品技术人员人数", spots(text, "6953")))

    def test_one_matching_place_is_enough(self):
        text = "净利润 700.00 600.00\n归属于母公司股东的净利润 700.00 600.00"
        self.assertIsNone(metric_problem("归母净利润", spots(text, "700")))

    def test_question(self):
        for metric, question, wrong in [
            ("流动负债合计", "资产负债率（负债合计除以资产总计）是多少？", True),
            ("流动负债合计", "流动负债占负债合计多少？", False), ("流动资产", "流动比率是多少？", False),
            ("负债合计", "负债合计是多少？", False), ("Total current liabilities", "What were total liabilities?", True),
            ("产品技术人员", "人均研发费用按研发人员算是多少？", True), ("净利润", "归母净利润是多少？", True),
            ("净利润", "归母净利润占净利润多少？", False), ("扣非归母净利润", "归母净利润减去扣非归母净利润是多少？", False),
        ]:
            self.assertEqual(question_problem(metric, question) is not None, wrong, (metric, question))


SEGMENTS = """营业收入
营业成本
毛利率
增值电信服务 200.00 80.00 60.00%
广告及互联网业
务推广服务 300.00 30.00 90.00%
合计 500.00 110.00 78.00%"""


class Segments(unittest.TestCase):
    def test_segment_is_not_the_whole_company(self):
        self.assertIn("业务推广服务", metric_problem("营业收入", spots(SEGMENTS, "300")).replace("业务务", "业务"))
        self.assertIsNone(metric_problem("营业收入", spots(SEGMENTS, "500")))
        self.assertIsNone(metric_problem("增值电信服务收入", spots(SEGMENTS, "200")))
        self.assertIsNone(metric_problem("营业收入", spots(SEGMENTS, "200"), "增值电信服务的毛利率是多少？"))

    def test_income_and_cost_must_match(self):
        self.assertIn("不是同一项", pair_problem(spots(SEGMENTS, "300"), spots(SEGMENTS, "80")))
        self.assertIsNone(pair_problem(spots(SEGMENTS, "300"), spots(SEGMENTS, "30")))
        self.assertIsNone(pair_problem(spots(SEGMENTS, "500"), spots(SEGMENTS, "110")))


class Period(unittest.TestCase):
    def check(self, period, text, number, year=2025):
        return period_problem(period, spots(text, number), year)

    def test_annual_columns(self):
        self.assertIsNone(self.check("2025年", ANNUAL, "9000"))
        self.assertIn("2024 年", self.check("2025年", ANNUAL, "8000"))
        self.assertIsNone(self.check("2024年", ANNUAL, "222"))  # 附注编号不算一列
        self.assertIsNone(self.check("2030年", ANNUAL, "12.50"))  # 第三列以后不判断

    def test_numbers_in_the_row_name_are_not_columns(self):
        text = "2025 年 2024 年 变动比例\n30 岁以下 2,056 2,226 -7.64%\n30~40 岁 1,034 839 23.24%\n40 ~50 岁 51 40 27.50%"
        for number, year in [("2056", 2025), ("2226", 2024), ("1034", 2025), ("839", 2024), ("51", 2025), ("40", 2024)]:
            other = 4049 - year
            self.assertIsNone(self.check(f"{year}年", text, number), number)
            self.assertIn(f"{year} 年", self.check(f"{other}年", text, number), number)

    def test_quarter_columns(self):
        for period, number, wrong in [("2025年第一季度", "11", False), ("2025年第四季度", "14", False), ("2024年第四季度", "24", False),
                                      ("2024年第四季度", "14", True), ("2025年第二季度", "13", True), ("2025年", "14", True),
                                      ("Q3 2025", "13", False)]:
            self.assertEqual(self.check(period, QUARTERLY, number) is not None, wrong, (period, number))
        one_year = QUARTERLY.split("\n", 5)[:5]
        one_year = "\n".join(one_year[1:] + ["营业收入 11.00 12.00 13.00 14.00"])
        self.assertIsNone(self.check("2025年第三季度", one_year, "13"))
        self.assertIn("2025年第三季度", self.check("2024年第四季度", one_year, "13"))

    def test_unclear_tables_are_left_alone(self):
        for text, number in [("本期 上期\n营业收入 5.00 4.00", "4"), ("2025 2024\nTotal net revenues(1) 33,172 31,797", "33172"),
                             ("2025年收入 5.00 元", "5")]:
            self.assertIsNone(self.check("2025年", text, number))

    def test_words(self):
        self.assertEqual((half_year("上半年"), half_year("second half of 2025"), half_year("2025年第四季度")), ({1, 2}, {3, 4}, set()))
        self.assertEqual(half_year("下半年是上半年的几倍"), {1, 2, 3, 4})
        self.assertEqual((report_year(["甲公司2025 年年度报告"]), report_year(["2025 Annual \nReport"]), report_year(["x"])), (2025, 2025, None))


class InAgent(unittest.TestCase):
    def box(self, text):
        return Toolbox({"doc_a": "甲.pdf"}, lambda key, query: [{"source": "甲.pdf", "page": 6, "text": text}],
                       {"doc_a": ["甲公司"]}, {"doc_a": 2025})

    def ask(self, text, question, *script):
        client = ScriptedClient([search()], *script)
        return FinanceAgent(self.box(text), client).ask(question), client

    def test_rejected_once_then_flagged(self):
        toolbox = self.box(ANNUAL)
        toolbox.remember_question("归母净利润占营业收入多少？")
        toolbox.run("search_report", {"document_id": "doc_a", "query": "q"})
        wrong = {"operation": "percentage", "values": [num("750.00", metric="归母净利润"), num("9,000.00")]}
        with self.assertRaisesRegex(ToolError, "少数股东"):
            toolbox.run("calculate", wrong)
        self.assertIn("少数股东", toolbox.run("calculate", wrong)["review"][0])
        right = {"operation": "percentage", "values": [num("700.00", metric="归母净利润"), num("9,000.00")]}
        self.assertNotIn("review", toolbox.run("calculate", right))

    def test_half_year_needs_both_quarters(self):
        q1, q2 = num("11.00", period="2025年第一季度"), num("12.00", period="2025年第二季度")
        out, client = self.ask(QUARTERLY, "2025 年上半年营业收入是多少？", "是 14.00 元。引用：第 6 页", [calc("sum", q1, q2)], "是 23.00 元。引用：第 6 页")
        self.assertIn("还缺第 1、2 季度", client.requests[2]["messages"][-1]["content"])
        self.assertEqual(out["issues"], [])

    def test_future_year(self):
        out, client = self.ask(QUARTERLY, "2026 年第一季度营业收入是多少？", "是 11.00 元。引用：第 6 页", "文档中没有足够信息")
        self.assertIn("不含 2026 年", out["steps"][0]["output"]["note"])
        self.assertIn("不是问题问的年份", client.requests[2]["messages"][-1]["content"])
        self.assertEqual(out["issues"], [])
        out, _ = self.ask("预计 2026 年资本开支约 10.50 亿元", "2026 年资本开支计划是多少？", "约 10.50 亿元。引用：第 6 页")
        self.assertEqual(out["issues"], [])  # 年报明确写了的计划可以回答

    def test_segment_mismatch_is_rejected(self):
        toolbox = self.box(SEGMENTS)
        toolbox.run("search_report", {"document_id": "doc_a", "query": "q"})
        with self.assertRaisesRegex(ToolError, "不是同一项"):
            toolbox.run("calculate", {"operation": "margin", "values": [
                num("300.00", metric="广告业务收入"), num("80.00", metric="电信服务成本")]})

    def test_unfinished_answer_is_sent_back(self):
        ratio = calc("percentage", num("9,000.00"), num("8,000.00", period="2025年", metric="总成本"))
        text = "2025年\n营业收入 9,000.00\n总成本 8,000.00"
        out, client = self.ask(text, "收入相当于成本的百分之多少？", [ratio], [ratio], "我将重新检查，请稍等。", "是 112.50%。引用：第 6 页")
        self.assertIn("review", out["steps"][1]["output"])
        self.assertIn("可以使用", out["steps"][2]["output"]["notes"][0])
        self.assertIn("还没有给出结论", client.requests[4]["messages"][-1]["content"])

    def test_decimal_places(self):
        toolbox = self.box("营业利润率 18% 17.55%")
        toolbox.run("search_report", {"document_id": "doc_a", "query": "q"})
        agent = FinanceAgent(toolbox, client=object())
        for question, answer, wrong in [("利润率？保留两位小数", "18%", True), ("利润率？保留两位小数", "17.55%", False),
                                        ("利润率？", "18%", False), ("Margin to two decimal places?", "It was 18% in that year.", True)]:
            self.assertEqual(any("位小数" in i for i in agent.find_issues(answer, question)), wrong, (question, answer))

    def test_basis_cannot_be_relabelled(self):
        text = "母公司利润表 2025 年度 2024 年度\n营业收入 177.00 166.00"
        values = [num("177.00", basis="母公司"), num("166.00", period="2024年", basis="母公司")]
        for question, wrong in [("营业收入增长多少？", True), ("母公司营业收入增长多少？", False)]:
            toolbox = self.box(text)
            toolbox.remember_question(question)
            toolbox.run("search_report", {"document_id": "doc_a", "query": "q"})
            if wrong:
                with self.assertRaisesRegex(ToolError, "不是合并口径"):
                    toolbox.run("calculate", {"operation": "growth_rate", "values": values})
            else:
                self.assertEqual(toolbox.run("calculate", {"operation": "growth_rate", "values": values})["result"], "6.63")

    def test_unit_hint(self):
        toolbox = self.box("(In millions)\nNet income 5,233 4,147")
        toolbox.run("search_report", {"document_id": "doc_a", "query": "q"})
        with self.assertRaisesRegex(ToolError, "请照抄 5,233"):
            toolbox.run("calculate", {"operation": "sum", "values": [num("5,233,000,000"), num("4,147")]})


if __name__ == "__main__":
    unittest.main()
