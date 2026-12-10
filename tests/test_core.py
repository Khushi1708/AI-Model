"""Run with:  python -m unittest discover -s tests -v"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.clustering import SemanticClusterer
from core.embedder import TextEmbedder
from core.entropy import semantic_entropy
from core.metrics import auroc
from core.pipeline import SemanticEntropyPipeline


class TestEntropy(unittest.TestCase):
    def test_single_cluster_zero_entropy(self):
        e = semantic_entropy({0: 1.0}, 8)
        self.assertEqual(e["raw_entropy"], 0.0)
        self.assertEqual(e["confidence_score"], 100.0)

    def test_uniform_is_max(self):
        e = semantic_entropy({i: 1 / 4 for i in range(4)}, 4)
        self.assertAlmostEqual(e["raw_entropy"], round(math.log(4), 4))
        self.assertAlmostEqual(e["normalized_entropy"], 1.0)
        self.assertTrue(e["is_hallucination_suspect"])


class TestClustering(unittest.TestCase):
    def setUp(self):
        self.c = SemanticClusterer(TextEmbedder(prefer_neural=False), 0.75)

    def test_paraphrases_merge(self):
        r = self.c.cluster(["The capital of Australia is Canberra.", "Canberra is Australia's capital city.",
                            "Australia's capital is Canberra."], "What is the capital of Australia?")
        self.assertEqual(len(r["clusters"]), 1)

    def test_conflicting_entities_split(self):
        r = self.c.cluster(["The capital of Australia is Canberra.", "The capital of Australia is Sydney."],
                           "What is the capital of Australia?")
        self.assertEqual(len(r["clusters"]), 2)

    def test_conflicting_numbers_split(self):
        r = self.c.cluster(["World War II ended in 1945.", "World War II ended in 1944."], "When did World War II end?")
        self.assertEqual(len(r["clusters"]), 2)


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = SemanticEntropyPipeline("simulation", use_wikipedia=False, prefer_neural_embedder=False)

    def run_q(self, q, **kw):
        return self.p.run(q, 8, 0.8, **kw)

    def test_confident_correct_is_verified(self):
        r = self.run_q("Who invented the telephone?")
        self.assertIn("Verified", r["overall_status"]["status"])
        self.assertFalse(r["verification"]["is_hallucination"])

    def test_confabulation_has_high_entropy(self):
        r = self.run_q("What was the first country to land a human on Mars?")
        self.assertTrue(r["entropy"]["is_hallucination_suspect"])
        self.assertTrue(r["verification"]["is_hallucination"])

    def test_consistently_wrong_is_caught_by_evidence_not_entropy(self):
        r = self.run_q("Who won the 2030 FIFA World Cup?")
        self.assertFalse(r["entropy"]["is_hallucination_suspect"])      # SE baseline misses it
        self.assertTrue(r["verification"]["is_hallucination"])          # SE-EV catches it
        self.assertTrue(r["verification"]["has_contradiction"])

    def test_custom_samples_wrong_year(self):
        r = self.run_q("Who discovered penicillin?",
                       custom_samples=["Alexander Fleming discovered penicillin in 1935."] * 4)
        self.assertTrue(r["verification"]["has_contradiction"])
        self.assertTrue(any(x["id"] == "R1" and x["triggered"] for x in r["verification"]["rules"]))

    def test_unknown_question_is_unverified_not_false(self):
        r = self.run_q("Who is the CEO of Zorblax?", custom_samples=["Maria Lopez is the CEO."] * 3)
        self.assertFalse(r["verification"]["evidence_found"])
        self.assertFalse(r["verification"]["has_contradiction"])

    def test_missing_api_key_falls_back_with_warning(self):
        os.environ.pop("OPENAI_API_KEY", None)
        p = SemanticEntropyPipeline("openai", "gpt-4o-mini", None, use_wikipedia=False, prefer_neural_embedder=False)
        r = p.run("What is the capital of Germany?", 4, 0.8)
        self.assertTrue(r["warnings"])
        self.assertEqual(len(r["responses"]), 4)

    def test_result_has_every_key_used_by_app_and_cli(self):
        r = self.run_q("What is the capital of Germany?")
        for k in ("question", "responses", "n_samples", "clustering", "entropy", "verification", "overall_status", "all_models"):
            self.assertIn(k, r)
        for k in ("clusters", "cluster_probabilities", "cluster_representatives", "cluster_labels", "similarity_matrix", "coords_2d"):
            self.assertIn(k, r["clustering"])


FAKE_WEB = [
    {"title": "Chandrayaan-3", "url": "https://en.wikipedia.org/wiki/Chandrayaan-3", "source": "Wikipedia",
     "snippet": "Chandrayaan-3 was an ISRO lunar mission. Its lander touched down near the lunar south pole on "
                "23 August 2023, making India the fourth country to land on the Moon."},
    {"title": "ISRO", "url": "https://en.wikipedia.org/wiki/ISRO", "source": "Wikipedia",
     "snippet": "The Indian Space Research Organisation is the national space agency of India."},
]


class TestOnlineMode(unittest.TestCase):
    def make(self, results):
        p = SemanticEntropyPipeline("simulation", use_wikipedia=False, prefer_neural_embedder=False, online_mode=True)
        p.searcher.search = lambda q, k=5: results   # no real network in unit tests
        return p

    def test_online_answer_comes_from_web_results(self):
        r = self.make(FAKE_WEB).run("When did Chandrayaan-3 land on the Moon?", 5, 0.8)
        self.assertTrue(r["online"]["used"])
        self.assertEqual(r["online"]["answer_mode"], "extractive")
        self.assertIn("2023", r["overall_status"]["answer"])
        self.assertTrue(r["verification"]["verification_source"].startswith("Live web search"))
        self.assertFalse(r["verification"]["has_contradiction"])

    def test_no_internet_falls_back_to_offline_with_warning(self):
        r = self.make([]).run("What is the capital of Germany?", 4, 0.8)
        self.assertFalse(r["online"]["used"])
        self.assertTrue(any("Online mode" in w for w in r["warnings"]))
        self.assertIn("Berlin", r["overall_status"]["answer"])

    def test_offline_run_reports_online_disabled(self):
        p = SemanticEntropyPipeline("simulation", use_wikipedia=False, prefer_neural_embedder=False)
        self.assertFalse(p.run("What is the capital of Germany?", 4, 0.8)["online"]["enabled"])


class TestMetrics(unittest.TestCase):
    def test_auroc(self):
        self.assertEqual(auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)


if __name__ == "__main__":
    unittest.main()
