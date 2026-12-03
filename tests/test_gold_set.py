import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data/eval/gold_turns.jsonl"


class GoldSetTests(unittest.TestCase):
    def test_rows_are_well_formed(self) -> None:
        rows = []
        with GOLD.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        self.assertGreaterEqual(len(rows), 20)
        ids = [row["id"] for row in rows]
        self.assertEqual(len(ids), len(set(ids)))
        l1s = {row["gold_l1"] for row in rows}
        for required in ("support", "explore", "reframe", "coping", "info", "risk", "process"):
            self.assertIn(required, l1s)
        for row in rows:
            self.assertTrue(row["user_text"].strip())
            self.assertIn(row["gold_intent_name"], row["acceptable_intents"])
            self.assertTrue(row["gold_intent_name"].startswith(row["gold_l1"]))


if __name__ == "__main__":
    unittest.main()
