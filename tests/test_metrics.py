import unittest

from scripts.datasets.metrics import (
    accuracy,
    classification_summary,
    intent_in_acceptable,
    macro_f1,
    mean_reciprocal_rank,
    recall_at_k,
)


class MetricsTests(unittest.TestCase):
    def test_recall_at_k_and_mrr(self) -> None:
        y_true = ["a", "b"]
        ranked = [["x", "a", "b"], ["b", "a"]]
        self.assertEqual(recall_at_k(y_true, ranked, 1), 0.5)
        self.assertEqual(recall_at_k(y_true, ranked, 2), 1.0)
        self.assertAlmostEqual(mean_reciprocal_rank(y_true, ranked), 0.75)

    def test_macro_f1_balanced(self) -> None:
        y = ["a", "b"]
        self.assertEqual(accuracy(y, y), 1.0)
        self.assertEqual(macro_f1(y, y), 1.0)

    def test_summary_includes_topk(self) -> None:
        summary = classification_summary(
            ["a", "b"],
            ["a", "a"],
            [["a"], ["b", "a"]],
            ks=(1, 2),
        )
        self.assertIn("recall@1", summary["recall_at_k"])
        self.assertEqual(summary["n"], 2)

    def test_acceptable_intents(self) -> None:
        self.assertTrue(intent_in_acceptable("support_grief", "support_grief", None))
        self.assertTrue(
            intent_in_acceptable(
                "coping_trauma",
                "support_trauma",
                ["support_trauma", "coping_trauma"],
            )
        )
        self.assertFalse(intent_in_acceptable("info_work", "support_trauma", ["support_trauma"]))


if __name__ == "__main__":
    unittest.main()
