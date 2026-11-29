"""Authenticated alias schedule replay and packing checks on CPU-only fixtures."""

import copy
import tempfile
import unittest
from pathlib import Path

from .custody import OPAQUE_MODE, load_opaque_order
from .forecast import validate_roster
from .ouro_fit import (
    check_schedule, opaque_order_attestation, packed_microbatches, training_order, translate_opaque_order,
    verify_opaque_layout,
)
from .ouro_model import Branch, Candidate
from .sealing import canonical_digest, publish


class OpaqueOrderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.family, cls.seed, cls.steps = "family", 19, 180
        cls.packing = {"effective_batch": 3, "microbatch_size": 2, "maximum_padded_token_loops_per_forward": 100}
        branch = Candidate((Branch((1, 2, 3), (2,), ()),), (4, 5), ())
        cls.native = {f"native_{index}": (branch, ()) for index in range(512)}
        cls.aliases = {key: canonical_digest(["public_alias", key]) for key in cls.native}
        cls.worker = {cls.aliases[key]: val for key, val in cls.native.items()}
        cls.original = training_order(cls.native, cls.family, cls.seed, cls.steps, cls.packing)
        cls.translated, cls.replay = translate_opaque_order(
            cls.original, cls.native, cls.aliases, cls.worker, cls.family, cls.seed, cls.steps, cls.packing
        )
        cls.attestation = opaque_order_attestation(cls.replay, native_panel_sha256="a" * 64,
                                                   source_panel_sha256="b" * 64, formatting_sha256="c" * 64,
                                                   packing_sha256="d" * 64)
        cls.job = {"seed": cls.seed, "steps": cls.steps, "padded_token_loops": cls.translated["padded_token_loops"],
                   "order_sha256": canonical_digest(cls.translated),
                   "opaque_order": {"path": "attestation.json", "sha256": canonical_digest(cls.attestation)}}

    def test_custody_replay_preserves_all_slots_and_native_order_is_unchanged(self):
        order = self.translated
        self.assertNotEqual(order["updates"], training_order(self.worker, self.family, self.seed, self.steps,
                                                            self.packing)["updates"])
        self.assertEqual(order["padded_token_loops"], self.original["padded_token_loops"])
        self.assertEqual(order["questions"], 540)
        inverse = {value: key for key, value in self.aliases.items()}
        for past, current in zip(self.original["updates"], order["updates"], strict=True):
            for left, right in zip(past, current, strict=True):
                self.assertEqual(left["ids"], [inverse[key] for key in right["ids"]])
                self.assertEqual(left["padded_token_loops"], right["padded_token_loops"])
        native_job = {key: value for key, value in self.job.items() if key != "opaque_order"}
        native_job["order_sha256"] = canonical_digest(self.original)
        check_schedule(self.original, self.native, self.family, native_job, self.packing)
        check_schedule(order, self.worker, self.family, self.job, self.packing, opaque=self.attestation)
        self.assertNotIn("crosswalk_sha256", self.attestation)

    def test_same_work_permutation_requires_the_signed_bytes(self):
        swapped = copy.deepcopy(self.translated)
        first = swapped["updates"][0][0]["ids"]
        first[0], first[1] = first[1], first[0]
        verify_opaque_layout(swapped, self.worker, self.family, self.seed, self.steps, self.packing)
        with self.assertRaisesRegex(ValueError, "schedule SHA mismatch"):
            check_schedule(swapped, self.worker, self.family, self.job, self.packing, opaque=self.attestation)
        with self.assertRaisesRegex(ValueError, "lacks the signed"):
            check_schedule(self.translated, self.worker, self.family, self.job, self.packing)

    def test_repacked_split_and_epoch_coverage_tampering(self):
        altered = copy.deepcopy(self.translated)
        ids = [key for batch in altered["updates"][0] for key in batch["ids"]]
        altered["updates"][0].reverse()
        self.assertEqual(altered["padded_token_loops"], self.translated["padded_token_loops"])
        with self.assertRaisesRegex(ValueError, "microbatch boundaries"):
            verify_opaque_layout(altered, self.worker, self.family, self.seed, self.steps, self.packing)
        for earlier, later in ((0, 15), (512, 538)):
            changed = copy.deepcopy(self.translated)

            def located(index):
                update = changed["updates"][index // self.packing["effective_batch"]]
                members = [key for batch in update for key in batch["ids"]]
                return members, index % self.packing["effective_batch"]

            source, pos = located(earlier)
            member = source[pos]
            current, dest = located(later)
            current[dest] = member
            changed["updates"][later // self.packing["effective_batch"]] = packed_microbatches(current, self.worker, self.packing)
            with self.assertRaisesRegex(ValueError, "repeats or omits"):
                verify_opaque_layout(changed, self.worker, self.family, self.seed, self.steps, self.packing)
        wrong_seed = {**self.translated, "seed": self.seed + 1}
        with self.assertRaisesRegex(ValueError, "seed or depth"):
            verify_opaque_layout(wrong_seed, self.worker, self.family, self.seed, self.steps, self.packing)
        bad = copy.deepcopy(self.translated)
        bad["updates"][0] = packed_microbatches(ids[:-1], self.worker, self.packing)
        with self.assertRaisesRegex(ValueError, "effective batch boundaries"):
            verify_opaque_layout(bad, self.worker, self.family, self.seed, self.steps, self.packing)

    def test_manifest_requires_replayed_attestation_and_rejects_seed_panel_substitution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packing = {"path": "packing.json", "sha256": publish(root / "packing.json", self.packing)}
            attestation = {**self.attestation, "packing_sha256": packing["sha256"]}
            job = {**self.job, "opaque_order": {"path": "attestation.json",
                   "sha256": publish(root / "attestation.json", attestation)}}
            entry = {"family": self.family, "source_id": "public",
                     "source_panel": {"path": "worker_panel.json", "sha256": self.attestation["source_panel_sha256"]},
                     "order_mode": OPAQUE_MODE, "jobs": [job, {**job, "seed": self.seed + 1}]}
            manifest = {"model": {"depth": 4}, "bindings": {
                "packing": packing, "formatting": {"path": "formatting.json", "sha256": attestation["formatting_sha256"]}},
                "roster": [entry, {"family": "second"}]}
            self.assertEqual(load_opaque_order(manifest, entry, job, root), attestation)
            with self.assertRaisesRegex(ValueError, "signed seed"):
                load_opaque_order(manifest, entry, {**job, "seed": self.seed + 1}, root)
            with self.assertRaisesRegex(ValueError, "signed source_panel"):
                load_opaque_order(manifest, {**entry, "source_panel": {"sha256": "0" * 64}}, job, root)
            del job["opaque_order"]
            with self.assertRaisesRegex(ValueError, "requires a custodian"):
                dict(validate_roster(manifest, root, {"work_regime": "fixed_updates", "steps": self.steps}, set(), set()))


if __name__ == "__main__":
    unittest.main()
