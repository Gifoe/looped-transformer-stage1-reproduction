"""Verify blind physical gates and whole-question donor assignments."""

from collections import Counter
import unittest

from physical_design import CHECKPOINT_ORDER, calibrate, confirm


def fixture(count, prefix="cal"):
    rows = [
        {"id": f"{prefix}:{i}", "group": f"{prefix}:{i}", "suffix_tokens": 4, "predecessor_class": "other"}
        for i in range(count)
    ]
    norms = {row["id"]: 1. + i % 320 / 320 for i, row in enumerate(rows)}
    captures = {
        checkpoint: {
            row["id"]: {"norm": norms[row["id"]], "scalar": .45 if step == 0 else ((i % 23) - 11) / 45}
            for i, row in enumerate(rows)
        }
        for step, checkpoint in enumerate(CHECKPOINT_ORDER)
    }
    return rows, captures


class DesignTest(unittest.TestCase):
    def test_first_eligible_checkpoint_and_permutations(self):
        rows, captures = fixture(320)
        lock = calibrate(rows, captures)
        self.assertEqual(lock["partition"], 1)
        self.assertEqual(lock["selected"], CHECKPOINT_ORDER[1])
        self.assertFalse(lock["screen"][0]["physical"]["passes"])
        self.assertEqual(lock["screen"][0]["physical"]["pooled_rms"], 0.)

        confirmation, confirm_bank = fixture(1280, "eval")
        result = confirm(confirmation, confirm_bank[CHECKPOINT_ORDER[1]], lock)
        mapped = result["mapped"]
        self.assertEqual(result["physical"]["support"], 1280)
        self.assertTrue(result["physical"]["passes"])
        for slot in range(4):
            self.assertEqual(Counter(row["donors"][slot]["id"] for row in mapped.values()), Counter(mapped.keys()))
        for item, row in mapped.items():
            ids = {donor["id"] for donor in row["donors"]}
            self.assertEqual(len(ids), 4)
            self.assertNotIn(item, ids)
            self.assertTrue(all(mapped[donor]["stratum"] == row["stratum"] for donor in ids))
            self.assertTrue(all(mapped[donor["id"]]["scalar"] == donor["scalar"] for donor in row["donors"]))

    def test_unknown_confirmation_stratum_remains_unsupported(self):
        rows, captures = fixture(320)
        lock = calibrate(rows, captures)
        confirmation, confirm_bank = fixture(1280, "eval")
        for row in confirmation[:300]:
            row["predecessor_class"] = "decimal"
        result = confirm(confirmation, confirm_bank[CHECKPOINT_ORDER[1]], lock)
        self.assertEqual(result["physical"]["support"], 980)
        self.assertFalse(result["physical"]["passes"])

    def test_gate_cannot_change_native_receiver_norm(self):
        rows, captures = fixture(320)
        captures[CHECKPOINT_ORDER[1]][rows[0]["id"]]["norm"] += 1.
        with self.assertRaisesRegex(ValueError, "changed the pre-write receiver norm"):
            calibrate(rows, captures)


if __name__ == "__main__":
    unittest.main()
