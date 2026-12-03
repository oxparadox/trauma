import unittest

from app.responses import ResponseIndex, ResponseRecord


def _record(response_id: str, text: str, intent: str = "support_trauma") -> ResponseRecord:
    l1, l2 = intent.split("_", 1)
    return ResponseRecord(
        id=response_id,
        text=text,
        intent_name=intent,
        l1=l1,
        l2=l2,
        domain="trauma",
        synthetic=False,
        source="Amod",
    )


class Bm25Tests(unittest.TestCase):
    def test_zero_score_padding_and_positive_rank(self) -> None:
        index = ResponseIndex(
            [
                _record("hit", "grounding after a flashback can help you stay present"),
                _record("miss", "the appointment is next week"),
            ]
        )
        ranked = index.retrieve(
            "flashbacks and grounding",
            intent_name="support_trauma",
            l1="support",
            top_k=2,
        )
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0][0].id, "hit")
        self.assertGreater(ranked[0][1], 0)
        self.assertEqual(ranked[1][1], 0.0)

    def test_english_tokenizer_drops_non_ascii_words(self) -> None:
        index = ResponseIndex([_record("ru", "поддержка и дыхание")])
        ranked = index.retrieve(
            "поддержка",
            intent_name="support_trauma",
            l1="support",
            top_k=1,
        )
        self.assertEqual(ranked[0][1], 0.0)


if __name__ == "__main__":
    unittest.main()
