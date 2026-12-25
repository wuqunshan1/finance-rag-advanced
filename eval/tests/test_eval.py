import tempfile
import unittest
from pathlib import Path

from eval.dataset import load_questions, validate
from eval.metrics import extract_numbers, grade_answer, mrr, paired_bootstrap, recall_at_k
from eval.run_agent import grade
from eval.run_eval import CachedEmbedder, CachedRewriter, evaluate, report

DOC = "a.pdf"
ROOT = Path(__file__).resolve().parents[2]


def chunk(i, page, text):
    return {"id": str(i), "page": page, "source": DOC, "text": text}


def question(**kw):
    base = dict(id="q1", doc=DOC, split="dev", type="数值", lang="en", question="revenue", history=[],
                evidence=[{"page": 1, "quote": "revenue was 5 million"}],
                answer={"kind": "number", "value": 5e6, "unit": "amount", "rel_tol": 0.005})
    return {**base, **kw}


class FakeClient:
    """假向量：统计两个词的次数，只用来测流程。"""
    calls = 0

    def embed_texts(self, texts):
        self.calls += len(texts)
        return [[t.count("revenue") + .01, t.count("risk") + .01] for t in texts]


class Metrics(unittest.TestCase):
    chunks = [chunk(0, 2, "revenue was 5 million"), chunk(1, 1, "Revenue\nwas 5 million"), chunk(2, 1, "risk")]
    ev = [{"page": 1, "quote": "revenue was 5 million"}, {"page": 1, "quote": "risk"}]

    def test_recall_needs_right_page(self):
        self.assertEqual([recall_at_k(self.chunks, self.ev, k) for k in (1, 2, 3)], [0, .5, 1])

    def test_any_equivalent_source_counts(self):
        ev = [{"page": 9, "quote": "elsewhere", "alts": [{"page": 1, "quote": "risk"}]}]
        self.assertEqual([recall_at_k(self.chunks, ev, k) for k in (2, 3)], [0, 1])

    def test_mrr(self):
        self.assertEqual(mrr(self.chunks, self.ev, 5), .5)
        self.assertEqual(mrr(self.chunks, self.ev, 1), 0)

    def test_bootstrap(self):
        self.assertEqual(paired_bootstrap([1, 1], [1, 1]), (0, 0))
        self.assertGreater(paired_bootstrap([1] * 9, [0] * 9)[0], 0)

    def test_numbers_across_units(self):
        gold = {"kind": "number", "value": 1.22e9, "unit": "amount", "rel_tol": .005}
        for text in ("$1.22 billion", "12.2 亿美元", "1,220 million", "１２．２亿"):
            self.assertEqual(grade_answer(text, gold), 1, text)
        self.assertEqual(grade_answer("9.4 亿美元", gold), 0)
        self.assertEqual(extract_numbers("61.0%"), [(61, "percent")])

    def test_citation_page_is_not_an_answer(self):
        gold = {"kind": "number", "value": 3, "unit": "amount", "rel_tol": 0}
        self.assertEqual(grade_answer("不清楚。\n引用：第 3 页", gold), 0)

    def test_citation_in_the_middle_keeps_the_rest(self):
        gold = {"kind": "number", "value": 75.79, "unit": "percent", "rel_tol": 0.001}
        self.assertEqual(grade_answer("- 甲\n - 引用：a.pdf 第 49 页。\n综上，增长 75.79%。\n引用：第 1 页", gold), 1)
        self.assertEqual(grade_answer("不确定。\n引用：第 1 页，75.79%", gold), 0)
        self.assertEqual(grade_answer("没有找到客户续费率。", {"kind": "abstain"}), 1)

    def test_agent_questions_accept_their_own_answers(self):
        for name in ("agent_2025", "agent_2025_test", "agent_2025_test2"):
            questions = load_questions(ROOT / f"eval/questions/{name}.jsonl")
            self.assertEqual(len({q["id"] for q in questions}), len(questions))
            for q in questions:
                right = "，".join(q["expected"]) or "文档中没有足够信息"
                self.assertTrue(grade(right, q["expected"]), q["id"])
                self.assertFalse(grade("是 123.45%", q["expected"]), q["id"])

    def test_abstain_and_points(self):
        self.assertEqual(grade_answer("文档中没有足够信息。", {"kind": "abstain"}), 1)
        self.assertEqual(grade_answer("The report does not mention it.", {"kind": "abstain"}), 1)
        self.assertEqual(grade_answer("CEO 是张三", {"kind": "abstain"}), 0)
        self.assertEqual(grade_answer("因为 cloud", {"kind": "points", "points": [["云", "cloud"], ["fee"]]}), .5)


class Dataset(unittest.TestCase):
    pages = {DOC: {1: "Revenue was\n5 million"}}

    def test_good(self):
        self.assertEqual(validate([question()], self.pages), [])

    def test_bad(self):
        for bad in (question(evidence=[{"page": 2, "quote": "revenue was"}]),
                    question(evidence=[{"page": 1, "quote": "made up"}]),
                    question(evidence=[]), question(doc="none.pdf"),
                    question(evidence=[{"page": 1, "quote": "x" * 101}]),
                    question(evidence=[{"page": 1, "quote": "revenue", "alts": [{"page": 1, "quote": "nope"}]}])):
            self.assertEqual(len(validate([bad], self.pages)), 1, bad)
        self.assertEqual(len(validate([question(), question()], self.pages)), 1)


class Pipeline(unittest.TestCase):
    chunks = {DOC: [chunk(0, 1, "risk risk"), chunk(1, 1, "revenue was 5 million"), chunk(2, 2, "other")]}

    def test_all_modes_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient()
            modes = ["vector", "bm25", "hybrid_old", "hybrid"]
            rows = evaluate([question()], self.chunks, modes, CachedEmbedder(client, "fake", Path(tmp)))
            self.assertEqual([r["recall"]["1"] for r in rows], [1, 1, 1, 1])
            self.assertEqual(client.calls, 4)
            again = evaluate([question()], self.chunks, modes, CachedEmbedder(None, "fake", Path(tmp)))
            self.assertEqual(rows, again)
            self.assertIn("hybrid", report(rows, modes, {}))

    def test_refusal_wordings(self):
        gold = {"kind": "abstain"}
        for text in ("年报没有给出月活数字", "文档未单独披露该收入", "文档中没有足够信息"):
            self.assertEqual(grade_answer(text, gold), 1, text)
        self.assertEqual(grade_answer("2026 年收入目标为 65 亿元", gold), 0)

    def test_rrf_keeps_bm25_only_top_hit(self):
        from backend.retrieval import fuse_rrf
        from eval.baseline import merge_results, rerank
        vec = [{**chunk(i, 1, f"v{i}"), "vector_score": .75 - i / 1000, "vector_distance": .3} for i in range(12)]
        hit = {**chunk(99, 1, "hit"), "bm25_score": 9.0}
        keyword = [hit] + [{**c, "bm25_score": 8.0} for c in vec[6:]]
        position = lambda results: [c["id"] for c in results].index("99") + 1
        self.assertGreater(position(rerank("q", merge_results(vec, keyword))), 5)
        self.assertLessEqual(position(fuse_rrf(vec, keyword)), 10)
        self.assertEqual(position(fuse_rrf(vec, [hit])), 1 + 1)

    def test_rrf_merges_scores(self):
        from backend.retrieval import fuse_rrf
        both = chunk(1, 1, "both")
        got = fuse_rrf([{**both, "vector_score": .8, "vector_distance": .2}],
                       [{**both, "bm25_score": 3.0}, {**chunk(2, 1, "only"), "bm25_score": 1.0}])
        self.assertEqual([c["id"] for c in got], ["1", "2"])
        self.assertEqual((got[0]["vector_score"], got[0]["bm25_score"], got[0]["rerank_score"]), (.8, 3.0, 1.0))
        self.assertEqual((got[1]["vector_score"], got[1]["vector_distance"]), (0.0, None))
        self.assertEqual(fuse_rrf([], []), [])

    def test_rewrite_only_for_follow_ups_and_cached(self):
        from types import SimpleNamespace as NS

        from backend.rewrite import QuestionRewriter
        sent = []

        def create(**kw):
            sent.append(kw["messages"][1]["content"])
            return NS(choices=[NS(message=NS(content=" revenue \n"))])

        model = QuestionRewriter(NS(chat=NS(completions=NS(create=create))))
        self.assertEqual(model.rewrite("full question", []), "full question")
        self.assertEqual(sent, [])
        qs = [question(), question(id="q2", question="and then?", history=[{"question": "上一问", "answer": "上一答"}])]
        with tempfile.TemporaryDirectory() as tmp:
            for source in (model, None):  # 第二次离线，只读缓存
                rows = evaluate(qs, self.chunks, ["bm25"], rewriter=CachedRewriter(source, "m", Path(tmp)))
                self.assertEqual([r["search_question"] for r in rows], ["revenue", "revenue"])
                self.assertEqual([r["recall"]["1"] for r in rows], [1, 1])
            with self.assertRaises(RuntimeError):
                CachedRewriter(None, "other", Path(tmp)).rewrite("and then?", qs[1]["history"])
        self.assertEqual(len(sent), 1)
        self.assertIn("上一问", sent[0])

    def test_ask_retrieves_with_rewritten_question(self):
        from unittest import mock

        from backend import main
        with mock.patch.object(main.QuestionRewriter, "rewrite", return_value="full"), \
                mock.patch.object(main, "hybrid_retrieve", return_value=[]) as search, \
                mock.patch.object(main, "AnswerGenerator") as gen:
            gen.return_value.answer.return_value = "ok"
            out = main.ask(main.AskRequest(collection_name="c", question="short", history=[{"question": "a"}]))
        self.assertEqual(search.call_args.kwargs["question"], "full")
        self.assertEqual(gen.return_value.answer.call_args.args[0], "short")
        self.assertEqual(out["search_question"], "full")

    def test_offline_never_calls_api(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            evaluate([question()], self.chunks, ["vector"], CachedEmbedder(None, "fake", Path(tmp)))

    def test_vector_score_matches_backend(self):
        import inspect

        from backend import index_store
        self.assertIn("1 / (1 + float(distance))", inspect.getsource(index_store.vector_search))
        self.assertIn('"hnsw:space": "cosine"', inspect.getsource(index_store.get_collection))


if __name__ == "__main__":
    unittest.main()
