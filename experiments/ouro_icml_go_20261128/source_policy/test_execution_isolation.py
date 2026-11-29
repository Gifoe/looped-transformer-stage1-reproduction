"""Test outcome custody with absent prompts, a resume, and a synthetic CPU decoder."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from .custody import ACCESS_MODES, score_index, seal_checkpoints
from .forecast import derive_source_write, forecast
from .ouro_capture import candidate_inputs
from .ouro_fit import fit, opaque_order_attestation, resume_training, training_order, translate_opaque_order, utc_now
from .ouro_model import Formatter, OuroRankOne
from .ouro_score import score
from .outcomes import analyze, bind_fits, load_outcome_panel
from .sealing import canonical, canonical_digest, publish, read_artifact
from .test_ouro_runtime import TinyOuro, TinyTokenizer
from .test_source_policy import StudyFixture


def attestation(role, contract, job):
    return {"version": 1, "role": role, "contract_sha256": contract, "worker_id": f"CPU_{job}", "job_id": job,
            "mounts": {scope: {"identity": f"fixture:{scope}", "mode": mode}
                       for scope, mode in ACCESS_MODES[role].items()}}


class ExecutionIsolationTest(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.study = study = StudyFixture(self.root)
        self.outcomes = self.root / "custodian_prompts"
        self.outcomes.mkdir()
        self.scores = self.root / "scorer_output"
        self.design = study.design_record
        self.design["model"]["write_dimension"] = 6
        self.design["roster"] = [self.design["roster"][3], self.design["roster"][0]]
        for entry in self.design["roster"]:
            entry["jobs"].reverse()
        ref = study.write(study.inputs, "execution_isolation", {"version": 1, "roles": ACCESS_MODES})
        self.design["bindings"]["execution_isolation"] = ref
        self.contract = ref["sha256"]
        self.packing = {"maximum_sequence_length": 64, "maximum_padded_token_loops_per_forward": 512,
                        "head_chunk_size": 8, "pad_token_id": 0, "effective_batch": 1, "microbatch_size": 1,
                        "gradient_clip": None, "snapshot_every": 100}
        letter = {"mode": "letter", "prompt": "{text}\n{options}?", "option_row": "{label}.{choice}",
                  "option_separator": " ", "continuation": " {label}", "labels": list("ABCDEFGHIJ"),
                  "normalization": "sum", "overflow": "error"}
        candidate = {"teacher": "letter", "candidate": "letter"}
        self.formatter = Formatter(TinyTokenizer(), {
            "version": 1, "formats": {"letter": letter}, "source": {"D": candidate, "A": candidate},
            "probe": {"p1": candidate, "p3": candidate},
            "outcome": {"outcome_small": {"candidate": "letter"}, "outcome_large": {"candidate": "letter"}},
            "fidelity_overflow": "error",
        }, self.packing)
        self.backend = OuroRankOne(TinyOuro(), torch.tensor([0.0, 0.3, -0.5, 0.2, 0.1, -0.4]), self.packing)
        self.design["bindings"]["packing"] = study.write(study.inputs, "isolated_packing", self.packing)
        self.design["bindings"]["formatting"] = study.write(study.inputs, "isolated_formatting", self.formatter.formatting)
        private = self.root / "private_custody"
        private.mkdir()
        self.orders = {}
        self.aliases = {}
        for family in self.design["roster"]:
            name = family["family"]
            native_ref = family["source_panel"]
            source = {row["id"]: row for row in read_artifact(study.inputs, native_ref)["rows"]}
            compiled = candidate_inputs(source, self.formatter, "source", name, with_teachers=False)
            if name == "D":
                # Only the custodian has the native inputs/crosswalk. D exercises opaque resume, A stays native.
                family["order_mode"] = "opaque_alias_v1"
                self.aliases[name] = {key: canonical_digest(["worker", key]) for key in source}
                aliases = self.aliases[name]
                worker_panel = {alias: {**source[key], "id": alias,
                                       "group": canonical_digest(["worker_group", source[key]["group"]])}
                                for key, alias in aliases.items()}
                worker_compiled = candidate_inputs(worker_panel, self.formatter, "source", name, with_teachers=False)
                family["source_panel"] = study.write(study.inputs, "opaque_worker_panel", {"family": name,
                                                     "rows": list(worker_panel.values())})
                (study.inputs / native_ref["path"]).rename(private / "native_panel.json")
                study.write(private, "private_crosswalk", aliases)
            for job in family["jobs"]:
                seed = job["seed"]
                plan = training_order(compiled, name, seed, job["steps"], self.packing)
                if name in self.aliases:
                    study.write(private, f"private_native_order_{seed}", plan)
                    plan, replay = translate_opaque_order(plan, compiled, aliases, worker_compiled,
                                                          name, seed, job["steps"], self.packing)
                    self.assertNotEqual(plan["updates"], training_order(worker_compiled, name, seed, job["steps"],
                                                                        self.packing)["updates"])
                    study.write(private, f"private_replay_{seed}", replay)
                    attestation = opaque_order_attestation(
                        replay, native_panel_sha256=native_ref["sha256"], source_panel_sha256=family["source_panel"]["sha256"],
                        formatting_sha256=self.design["bindings"]["formatting"]["sha256"],
                        packing_sha256=self.design["bindings"]["packing"]["sha256"])
                    job["opaque_order"] = study.write(study.inputs, f"opaque_order_{seed}", attestation)
                order_ref = study.write(study.fits, f"isolated_order_{name}_{seed}", plan)
                self.orders[name, seed] = order_ref
                job.update(order_sha256=order_ref["sha256"], padded_token_loops=plan["padded_token_loops"])
        self.design_sha = canonical_digest(self.design)

    def publish_forecast(self):
        study = self.study
        source_index = study.capture_record
        teacher = read_artifact(study.captures, source_index["target_teacher"])
        for row in teacher:
            row["objective_gradient"].extend([0, 0, 0, 0])
        index = {"design_sha256": self.design_sha, "families": {},
                 "target_teacher": study.write(study.captures, "isolated_teacher", teacher),
                 "selection_access": attestation("selection", self.contract, "capture")}
        row = read_artifact(study.inputs, self.design["fidelity"])["rows"][0]
        fid = self.formatter.fidelity(row)
        native = self.backend.next_token_nll(fid)
        for family in self.design["roster"]:
            name = family["family"]
            payload = read_artifact(study.captures, source_index["families"][name])
            payload["design_sha256"] = self.design_sha
            for observation in payload["source"]:
                observation["objective_gradient"].extend([0, 0, 0, 0])
                if name in self.aliases:
                    observation["id"] = self.aliases[name][observation["id"]]
            source = {row["id"]: row for row in read_artifact(study.inputs, family["source_panel"])["rows"]}
            write, *_ = derive_source_write(payload["source"], source, self.design["recipe"], 6)
            payload["write_sha256"] = canonical_digest(write)
            payload["fidelity"] = [{"id": row["id"], "tokens": len(fid.targets),
                                    "native_nll_sum": native, "controlled_nll_sum": native + 0.01}]
            index["families"][name] = study.write(study.captures, f"isolated_capture_{name}", payload)
        record = forecast(self.design, self.design_sha, study.inputs, index, canonical_digest(index), study.captures,
                          "2020-01-01T00:00:00Z", access=attestation("selection", self.contract, "forecast"))
        return record, canonical_digest(record)

    def run_fit(self, record, sha, family, seed, suffix="fit"):
        return fit(self.backend, self.formatter, self.design, self.design_sha, self.study.inputs, record, sha, family, seed,
                   self.study.fits, self.orders[family, seed], access=attestation("fitting", self.contract, suffix))

    def run_score(self, record, sha, seal, seal_sha, family, seed, **kwargs):
        return score(self.backend, self.formatter, self.design, self.design_sha, self.study.inputs, record, sha,
                     seal, seal_sha, family, seed, self.study.fits, self.outcomes, self.scores,
                     access=attestation("scoring", self.contract, f"score_{family}_{seed}"), **kwargs)

    def test_fit_resume_before_private_prompt_mount_and_full_blind_release(self):
        prompts = self.outcomes / self.design["outcome"]["path"]
        self.assertFalse(prompts.exists())
        normal_open = Path.open
        forbidden = {prompts.name, self.study.gold.name} | {path.name for path in (self.root / "private_custody").iterdir()}
        def deny_protected(path, *args, **kw):
            if path.name in forbidden:
                raise AssertionError(f"restricted worker attempted protected read: {path.name}")
            return normal_open(path, *args, **kw)

        with patch.object(Path, "open", deny_protected):
            record, sha = self.publish_forecast()
            fit_forbidden = {self.design[name]["path"] for name in ("probe", "fidelity", "outcome_index")}
            forbidden.update(fit_forbidden)
            with self.assertRaises(FileNotFoundError):
                seal_checkpoints(self.design, self.design_sha, record, sha, self.study.fits, self.contract, utc_now())
            first = next(iter(self.orders))
            def interrupt(*args, **kwargs):
                resume_training(*args, **kwargs, stop_after=3)
                raise InterruptedError("synthetic worker interruption")
            with patch("source_policy.ouro_fit.resume_training", side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    self.run_fit(record, sha, *first, suffix="original")
            interrupted_order = self.study.fits / self.orders[first]["path"]
            original_order_bytes = interrupted_order.read_bytes()
            interrupted_order.write_bytes(original_order_bytes + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.run_fit(record, sha, *first, suffix="resumed")
            interrupted_order.write_bytes(original_order_bytes)
            refs = {first: self.run_fit(record, sha, *first, suffix="resumed")}
            for key in tuple(self.orders)[1:]:
                refs[key] = self.run_fit(record, sha, *key)
            receipt = read_artifact(self.study.fits, refs[first])
            self.assertNotIn("predictions", receipt)
            lock = read_artifact(self.study.fits, receipt["fit_lock"])
            self.assertEqual(lock["opaque_order_sha256"], self.design["roster"][0]["jobs"][0]["opaque_order"]["sha256"])
            self.assertNotIn("private_native_order", str(lock))
            self.assertEqual([event["attestation"]["job_id"] for event in receipt["access"]], ["original", "resumed"])
            with patch("source_policy.ouro_fit.resume_training", side_effect=AssertionError("completed fit retrained")):
                self.assertEqual(self.run_fit(record, sha, *first), refs[first])
            seal = seal_checkpoints(self.design, self.design_sha, record, sha, self.study.fits, self.contract, utc_now())
            forbidden.difference_update(fit_forbidden)
        self.assertEqual([(row["family"], row["seed"]) for row in seal["checkpoints"]], list(self.orders))
        seal_sha = canonical_digest(seal)
        with patch("source_policy.ouro_score.load_outcome_panel", side_effect=AssertionError("early prompt read")):
            with self.assertRaisesRegex(ValueError, "after the complete checkpoint"):
                self.run_score(record, sha, seal, seal_sha, *first, started_at=seal["sealed_at"])
            wrong = {**seal, "checkpoints": seal["checkpoints"][:-1]}
            with self.assertRaisesRegex(ValueError, "complete ordered fit evidence"):
                self.run_score(record, sha, wrong, canonical_digest(wrong), *first)
            checkpoint = self.study.fits / receipt["checkpoint"]["path"]
            saved = checkpoint.read_bytes()
            checkpoint.write_bytes(saved + b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.run_score(record, sha, seal, seal_sha, *first)
            checkpoint.write_bytes(saved)
            parked = checkpoint.with_suffix(".offline")
            checkpoint.rename(parked)
            with self.assertRaises(FileNotFoundError):
                self.run_score(record, sha, seal, seal_sha, *first)
            parked.rename(checkpoint)
            allowed_scores = self.scores
            self.scores = self.study.fits
            try:
                with self.assertRaisesRegex(ValueError, "roots must be disjoint"):
                    self.run_score(record, sha, seal, seal_sha, *first)
            finally:
                self.scores = allowed_scores
        sealed_files = {p: p.read_bytes() for p in self.study.fits.rglob("*") if p.is_file()}
        publish(prompts, {"altered": True})
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.run_score(record, sha, seal, seal_sha, *first)
        prompts.unlink()
        publish(prompts, self.study.outcome)
        for family_seed in self.orders:
            self.run_score(record, sha, seal, seal_sha, *family_seed)
        self.assertEqual({p: p.read_bytes() for p in sealed_files}, sealed_files)
        index = score_index(self.design, self.design_sha, sha, seal_sha, self.scores)
        self.assertEqual([(row["family"], row["seed"]) for row in index["scores"]], list(self.orders))
        public = (self.design, self.design_sha, self.study.inputs, record, sha, index, canonical_digest(index), self.study.fits)
        custody = {"checkpoint_seal": seal, "checkpoint_seal_sha": seal_sha, "score_root": self.scores}
        with patch.object(Path, "open", deny_protected):
            gate, _, _, _ = bind_fits(*public, utc_now(), **custody)
            with self.assertRaisesRegex(ValueError, "before fit evidence"):
                analyze(*public, gate, canonical_digest(gate), self.study.gold, gate["sealed_at"], **custody)
        self.assertEqual(gate["custody"], "separate_score_process")
        result = analyze(*public, gate, canonical_digest(gate), self.study.gold, utc_now(), **custody)
        self.assertEqual(set(result["protocol_reports"]), {"outcome_small", "outcome_large"})
        malformed = {**self.study.outcome, "rows": [{**self.study.outcome["rows"][0], "gold": 0}, *self.study.outcome["rows"][1:]]}
        outcome_ref = self.study.write(self.outcomes, "gold_in_prompt", malformed)
        with self.assertRaisesRegex(ValueError, "outcome: unexpected fields"):
            load_outcome_panel({**self.design, "outcome": outcome_ref}, self.study.inputs, outcome_root=self.outcomes)
        malformed["rows"][0].pop("gold")
        malformed["rows"][0]["text_sha256"] = "0" * 64
        outcome_ref = self.study.write(self.outcomes, "wrong_text_hash", malformed)
        with self.assertRaisesRegex(ValueError, "outcome index mismatch"):
            load_outcome_panel({**self.design, "outcome": outcome_ref}, self.study.inputs, outcome_root=self.outcomes)
        ref = index["scores"][0]["receipt"]
        scored = read_artifact(self.scores, ref)
        scored["outcome_panel_sha256"] = "0" * 64
        (self.scores / ref["path"]).write_bytes(canonical(scored))
        reindexed = score_index(self.design, self.design_sha, sha, seal_sha, self.scores)
        tampered = (*public[:5], reindexed, canonical_digest(reindexed), self.study.fits)
        with self.assertRaisesRegex(ValueError, "blind score receipt binding mismatch"):
            bind_fits(*tampered, utc_now(), **custody)


if __name__ == "__main__":
    unittest.main()
