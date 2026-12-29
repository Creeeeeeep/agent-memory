import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import benchmark
from retrieval_demo import build_index, query_tokens, score, tokenize


class RetrievalTests(unittest.TestCase):
    def test_known_single_character_and_paraphrase(self):
        index = build_index()
        for q in ("房", "租", "上次说的那个住处后来怎么定的"):
            with self.subTest(query=q):
                self.assertEqual(score(query_tokens(q, "expanded"), *index)[0][1], "m01")

    def test_expansion_is_optional(self):
        self.assertNotIn("房子", query_tokens("住处", "raw"))
        self.assertNotIn("房子", query_tokens("住处", "keywords"))
        self.assertIn("房子", query_tokens("住处", "expanded"))

    def test_empty_or_unknown_query(self):
        for q in ("", "怎样", "无", "压路机"):
            self.assertEqual(score(query_tokens(q, "expanded"), *build_index()), [])

    def test_no_tokens_across_separators(self):
        self.assertEqual(tokenize("甲，乙12丙AbC丁"), {"12", "abc"})

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            build_index([("x", "相机", "a"), ("x", "车票", "b")])

    def test_ties_are_ordered_by_id(self):
        index = build_index([("b", "主题", "a"), ("a", "主题", "b")])
        self.assertEqual([r[1] for r in score({"主题"}, *index)], ["a", "b"])

    def test_postings_match_exhaustive_scoring(self):
        corpus = benchmark.DOCUMENTS
        index = build_index(corpus)
        for question, _, _ in benchmark.CASES:
            terms = query_tokens(question, "expanded")
            expected = []
            for key, text, label in corpus:
                tokens = tokenize(text)
                total = 0
                for term in sorted(terms & tokens):
                    df = sum(term in tokenize(doc) for _, doc, _ in corpus)
                    total += math.log(1 + (len(corpus) - df + 0.5) / (df + 0.5))
                if total:
                    expected.append((round(total / (1 + len(tokens) / 40), 3), key, label, text))
            expected.sort(key=lambda row: (-row[0], row[1]))
            self.assertEqual(score(terms, *index), expected, question)

    def test_metrics_use_separate_denominators(self):
        rows = [("a", "x", {"raw": ["y", "x"]}), ("b", None, {"raw": ["x"]}),
                ("c", None, {"raw": []}), ("d", "y", {"raw": []})]
        self.assertEqual(benchmark.metrics(rows, "raw"), (0, 1, 2, 1, 2))

    def test_fixture_gold_ids_and_reference(self):
        doc_ids = {key for key, _, _ in benchmark.DOCUMENTS}
        for question, gold, predictions in benchmark.evaluate():
            self.assertEqual("reference" in predictions, gold is not None, question)
            if gold is not None:
                self.assertIn(gold, doc_ids)
