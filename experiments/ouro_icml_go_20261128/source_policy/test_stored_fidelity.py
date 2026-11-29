"""Verify exact-token fidelity against synthetic data and the pinned tokenizer."""

import copy
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer

from .fidelity import ARTICLE_COUNT, ARTICLE_TARGETS, BANK_TARGETS, OURO_MODEL_SHA, OURO_TOKENIZER_SHA
from .forecast import fidelity_cost, public_panels, validate_fidelity_panel
from .ouro_capture import count_policy_work, fidelity_rows
from .ouro_model import DEPTH, Formatter, batch_work
from .outcomes import bind_fits
from .sealing import canonical_digest, read_artifact, verify_artifact
from .test_source_policy import StudyFixture, sha


HERE = Path(__file__).resolve().parent
TOKENIZER_DIR = HERE.parent / "natural_gate_followup/assets/tokenizer"


def non_roundtripping_slice():
    verify_artifact(TOKENIZER_DIR, {"path": "tokenizer.json", "sha256": OURO_TOKENIZER_SHA})
    tokenizer = Tokenizer.from_file(str(TOKENIZER_DIR / "tokenizer.json"))
    fixture = " snow dragon quasar \u00faz \u732b \U0001fae0 " + " synthetic text details " * 100
    encoded = tokenizer.encode(fixture, add_special_tokens=False).ids
    for start in range(len(encoded) - ARTICLE_TARGETS):
        window = encoded[start:start + ARTICLE_TARGETS + 1]
        reconstructed = tokenizer.encode(tokenizer.decode(window), add_special_tokens=False).ids
        if window != reconstructed:
            return window, reconstructed
    raise AssertionError("the pinned tokenizer produced no non-roundtripping slice")


def synthetic_bank(window):
    return {"version": 1, "mode": "stored_token_ids", "tokenizer_sha256": OURO_TOKENIZER_SHA, "rows": [
        {"id": f"article_{index}", "text_sha256": sha(f"synthetic article {index}"),
         "token_ids": window if index == 0 else window[:-1] + [40_000 + index]}
        for index in range(ARTICLE_COUNT)
    ]}


class NoRetokenization:
    def encode(self, *args, **kwargs):
        raise AssertionError("a stored fidelity window must never reach the tokenizer")


class MeterStub:
    """Return synthetic NLL values without invoking a backbone."""

    def __init__(self):
        self.forward_work = 0

    def next_token_nll(self, branch, write=None, tag=None):
        self.forward_work += batch_work([branch])
        return float(len(branch.targets) + (0 if write is None else 2))


def fidelity_formatter(**packing_overrides):
    format_entry = {"mode": "letter", "prompt": "{text}{options}", "option_row": "{label}{choice}",
                    "option_separator": " ", "continuation": " {label}", "labels": list("ABCDEFGHIJ"),
                    "normalization": "sum", "overflow": "error"}
    choice = {"candidate": "letter", "teacher": "letter"}
    formatting = {"version": 1, "formats": {"letter": format_entry}, "source": {"source": choice},
                  "probe": {"probe": choice}, "outcome": {"outcome": {"candidate": "letter"}},
                  "fidelity_overflow": "error"}
    packing = {"maximum_sequence_length": 128, "pad_token_id": 0, **packing_overrides}
    return Formatter(NoRetokenization(), formatting, packing)


class StoredFidelityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.window, cls.reconstructed = non_roundtripping_slice()
        cls.bank = synthetic_bank(cls.window)

    def test_non_roundtripping_slice_retains_every_predictor_and_target(self):
        self.assertNotEqual(self.window, self.reconstructed)
        row = self.bank["rows"][0]
        branch = fidelity_formatter().fidelity(row)
        self.assertEqual(branch.tokens, tuple(self.window[:-1]))
        self.assertEqual(branch.predictors, tuple(range(128)))
        self.assertEqual(branch.targets, tuple(self.window[1:]))
        self.assertEqual(branch.token_ids_sha256, canonical_digest(self.window))
        for packing in ({"maximum_sequence_length": 127}, {"pad_token_id": 1}):
            with self.assertRaisesRegex(ValueError, "no-truncation"):
                fidelity_formatter(**packing).fidelity(row)
        truncated = fidelity_formatter()
        truncated.formatting["fidelity_overflow"] = "tail"
        with self.assertRaisesRegex(ValueError, "no-truncation"):
            truncated.fidelity(row)

    def test_signed_bank_identity_and_mode_fail_closed(self):
        for update, expected in (
            ({"version": True}, "version or mode"),
            ({"mode": "mixed"}, "version or mode"),
            ({"tokenizer_sha256": "0" * 64}, "different tokenizer"),
            ({"rows": self.bank["rows"][:-1]}, "512 unique articles"),
            ({"rows": self.bank["rows"][:-1] + [self.bank["rows"][0]]}, "duplicate id"),
        ):
            with self.subTest(update=tuple(update)):
                with self.assertRaisesRegex(ValueError, expected):
                    validate_fidelity_panel({**self.bank, **update}, {}, set(), set(), prospective=True)
        with self.assertRaisesRegex(ValueError, "unexpected fields"):
            validate_fidelity_panel({"rows": [
                {"id": "text", "text": "legacy", "text_sha256": sha("text")}, self.bank["rows"][0]
            ]}, {}, set(), set(), prospective=False)
        for invalid in (self.window[:-1], self.window + [1], [0] + self.window[1:],
                        [49_152] + self.window[1:], [True] + self.window[1:]):
            with self.assertRaisesRegex(ValueError, "exactly 129|invalid Ouro token"):
                fidelity_formatter().fidelity({**self.bank["rows"][0], "token_ids": invalid})

    def test_full_bank_work_and_same_length_receipt_tampering(self):
        fidelity = validate_fidelity_panel(self.bank, {}, set(), set(), prospective=True)
        formatter = fidelity_formatter()
        branches = {key: formatter.fidelity(row) for key, row in fidelity.items()}
        work = 2 * DEPTH * BANK_TARGETS
        recipe = {"selector_cost_cap": {"mode": "capped", "padded_token_loops": work}}
        self.assertEqual(count_policy_work({}, {}, branches, recipe)["preservation"], work)
        recipe["selector_cost_cap"]["padded_token_loops"] -= 1
        with self.assertRaisesRegex(ValueError, "before capture"):
            count_policy_work({}, {}, branches, recipe)
        backend = MeterStub()
        captures = fidelity_rows(backend, branches, write=object())
        self.assertEqual(backend.forward_work, work)
        scored = fidelity_cost(captures, fidelity)
        self.assertEqual(scored["tokens"], 65_536)
        self.assertEqual(scored["nats_per_token"], 2 / 128)
        self.assertEqual(len(scored["baseline"]), 512)
        captures[0]["token_ids_sha256"] = canonical_digest(self.window[1:] + [40000])
        with self.assertRaisesRegex(ValueError, "differ from the sealed bank"):
            fidelity_cost(captures, fidelity)
        captures[0]["token_ids_sha256"] = branches[captures[0]["id"]].token_ids_sha256
        captures[0]["tokens"] -= 1
        with self.assertRaisesRegex(ValueError, "128 targets"):
            fidelity_cost(captures, fidelity)

    def test_public_target_index_screened_without_opening_outcomes_or_gold(self):
        with tempfile.TemporaryDirectory() as directory:
            study = StudyFixture(Path(directory))
            study.gold.rename(study.gold.with_suffix(".offline"))
            study.design_record["model"]["checkpoint_sha256"] = OURO_MODEL_SHA
            with self.assertRaisesRegex(ValueError, "requires the versioned"):
                public_panels(study.design_record, study.inputs)
            ref = study.write(study.inputs, "stored_fidelity", self.bank)
            study.design_record["fidelity"] = ref
            self.assertFalse((study.inputs / study.design_record["outcome"]["path"]).exists())
            _, _, loaded, *_ = public_panels(study.design_record, study.inputs)
            self.assertEqual(len(loaded), 512)
            base_index = study.design_record["outcome_index"]
            for field, value in (("id", self.bank["rows"][0]["id"]), ("text_sha256", self.bank["rows"][0]["text_sha256"])):
                outcome_index = copy.deepcopy(read_artifact(study.inputs, base_index))
                outcome_index["rows"][0][field] = value
                study.design_record["outcome_index"] = study.write(study.inputs, f"collision_{field}", outcome_index)
                with self.assertRaisesRegex(ValueError, "outcome index overlaps"):
                    public_panels(study.design_record, study.inputs)
            file = study.inputs / ref["path"]
            file.write_bytes(file.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                public_panels(study.design_record, study.inputs)

    def test_forecast_and_fit_gate_bind_the_same_exact_token_bank(self):
        with tempfile.TemporaryDirectory() as directory:
            study = StudyFixture(Path(directory))
            study.gold.rename(study.gold.with_suffix(".offline"))
            bank_ref = study.write(study.inputs, "runtime_fidelity", self.bank)
            study.design_record["fidelity"] = bank_ref
            study.design_ref = study.write(study.inputs, "runtime_design", study.design_record)
            design_sha = study.design_ref["sha256"]
            study.capture_record["design_sha256"] = design_sha
            rows = [{"id": row["id"], "tokens": ARTICLE_TARGETS, "native_nll_sum": 128.0, "controlled_nll_sum": 128.0,
                     "token_ids_sha256": canonical_digest(row["token_ids"])} for row in self.bank["rows"]]
            for family, ref in list(study.capture_record["families"].items()):
                payload = read_artifact(study.captures, ref)
                payload["design_sha256"] = design_sha
                payload["fidelity"] = rows
                study.capture_record["families"][family] = study.write(study.captures, f"runtime_capture_{family}", payload)
            study.capture_ref = study.write(study.captures, "runtime_capture", study.capture_record)
            forecast = study.do_forecast()
            self.assertEqual(forecast["fidelity_panel_sha256"], bank_ref["sha256"])
            self.assertTrue(all(row["fidelity_tokens"] == BANK_TARGETS for row in forecast["families"].values()))
            forecast_sha = canonical_digest(forecast)
            index = study.make_fits(forecast_sha)
            for family, receipts in index["families"].items():
                for seed, ref in list(receipts.items()):
                    payload = read_artifact(study.fits, ref)
                    payload["fidelity"] = study.write(study.fits, f"stored_fitted_fidelity_{family}_{seed}", rows)
                    receipts[seed] = study.write(study.fits, f"stored_receipt_{family}_{seed}", payload)
            index_sha = canonical_digest(index)
            blind = (study.design_record, design_sha, study.inputs, forecast, forecast_sha, index, index_sha, study.fits)
            gate, *_ = bind_fits(*blind, "2026-11-28T00:00:20Z")
            self.assertEqual(gate["fidelity_panel_sha256"], bank_ref["sha256"])
            self.assertTrue(all(run["fitted_fidelity_tokens"] == BANK_TARGETS for fits in gate["fits"].values() for run in fits))
            tampered = copy.deepcopy(rows)
            tampered[1]["token_ids_sha256"] = rows[0]["token_ids_sha256"]
            receipt = read_artifact(study.fits, index["families"]["A"]["17"])
            receipt["fidelity"] = study.write(study.fits, "changed_fitted_fidelity", tampered)
            index["families"]["A"]["17"] = study.write(study.fits, "changed_stored_receipt", receipt)
            new_blind = (*blind[:6], canonical_digest(index), study.fits)
            with self.assertRaisesRegex(ValueError, "differ from the sealed bank"):
                bind_fits(*new_blind, "2026-11-28T00:00:20Z")


if __name__ == "__main__":
    unittest.main()
