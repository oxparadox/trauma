import unittest

from scripts.datasets.labels import L1_CHECK_ORDER, infer_l1_with_reason, infer_l2, label_turn


class LabelTests(unittest.TestCase):
    def test_user_risk_beats_later_cues(self) -> None:
        l1, reason = infer_l1_with_reason(
            "I want to die",
            "I hear how hard this is. Let's try a breathing technique.",
        )
        self.assertEqual(l1, "risk")
        self.assertEqual(reason, "user_risk_cue")

    def test_first_match_order_prefers_process_over_support(self) -> None:
        self.assertEqual(L1_CHECK_ORDER[1], "process")
        l1, reason = infer_l1_with_reason(
            "I feel sad",
            "Between sessions, I'm here and I hear you.",
        )
        self.assertEqual(l1, "process")
        self.assertEqual(reason, "first_cue:process")

    def test_fallback_support(self) -> None:
        l1, reason = infer_l1_with_reason("hello", "okay")
        self.assertEqual(l1, "support")
        self.assertEqual(reason, "fallback")

    def test_label_turn_shape(self) -> None:
        labels = label_turn("I have flashbacks after the assault", "That sounds valid.", domain="trauma")
        self.assertEqual(len(labels), 2)
        self.assertEqual(infer_l2("flashbacks after the assault", "", domain="trauma"), "trauma")


if __name__ == "__main__":
    unittest.main()
