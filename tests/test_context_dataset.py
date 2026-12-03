import unittest

from scripts.datasets.build_context_examples import build_examples


def row(dialogue, turn, split="train", user=None, answer=None, label="support_general"):
    return {
        "dialogue_id": dialogue,
        "turn_id": turn,
        "split": split,
        "source": "tide",
        "synthetic": True,
        "domain": "trauma",
        "user_text": user or f"user-{turn}",
        "gold_response": answer or f"assistant-{turn}",
        "labels": label.split("_", 1),
    }


class ContextDatasetTests(unittest.TestCase):
    def test_context_contains_only_strictly_prior_turns(self):
        examples = build_examples([
            row("d1", 0, user="u0", answer="a0"),
            row("d1", 1, user="u1", answer="a1"),
            row("d1", 2, user="u2", answer="a2"),
        ])
        current = examples[2]
        self.assertIn("[USER] u0", current["history_all"])
        self.assertIn("[ASSISTANT] a1", current["history_all"])
        self.assertIn("[CURRENT_USER] u2", current["history_all"])
        self.assertNotIn("[ASSISTANT] a2", current["history_all"])
        self.assertNotIn("target_response", current)

    def test_history_windows_are_bounded(self):
        examples = build_examples([row("d1", i) for i in range(5)])
        last = examples[-1]
        self.assertNotIn("user-0", last["history_1"])
        self.assertIn("user-3", last["history_1"])
        self.assertIn("user-2", last["history_3"])
        self.assertNotIn("user-1", last["history_1"])

    def test_dialogue_split_leakage_fails(self):
        with self.assertRaisesRegex(ValueError, "Dialogue leakage"):
            build_examples([
                row("d1", 0, split="train"),
                row("d1", 1, split="test"),
            ])

    def test_duplicate_turn_ids_fail(self):
        with self.assertRaisesRegex(ValueError, "Duplicate turn_id"):
            build_examples([row("d1", 0), row("d1", 0)])


if __name__ == "__main__":
    unittest.main()
