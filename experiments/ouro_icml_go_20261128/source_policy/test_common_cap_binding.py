"""Exercise shared-forecast commitment with real native and translated CPU schedules."""

from contextlib import redirect_stdout
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from . import ouro_runtime
from .__main__ import main as source_policy_main
from .common_cap import FIXED_STEPS, MAX_STEPS, prefix_under_cap
from .common_cap_binding import bind_shared_forecast, build_binding, build_indexed_binding, truncate_order
from .custody import ACCESS_MODES, score_index, seal_checkpoints, seal_joint_checkpoints
from .forecast import forecast
from .outcomes import analyze, bind_fits, bind_outcome_proxy_gate
from .ouro_capture import candidate_inputs
from .ouro_fit import fit, opaque_order_attestation, training_order, translate_opaque_order, utc_now
from .ouro_model import Formatter, batch_work
from .ouro_score import score, verify_before_prompt_access
from .sealing import canonical_digest, publish, read_artifact, read_json
from .test_execution_isolation import attestation
from .test_ouro_runtime import TinyTokenizer
from .test_source_policy import StudyFixture


class JointFixtureBackend:
    device = torch.device("cpu")

    def __init__(self, packing):
        self.packing = packing
        self.read = torch.tensor([1.0, 0.0])
        self.meter = {}

    def zeros(self, grad):
        return torch.zeros(2, requires_grad=grad)

    def candidates(self, items, write=None, *, tag=None, **kwargs):
        if tag is not None:
            counters = self.meter.setdefault(tag, {"padded_token_loops": 0, "cpu_seconds": 0, "gpu_seconds": 0})
            counters["padded_token_loops"] += batch_work([branch for request in items for branch in request.branches])
        if write is None:
            write = torch.zeros(2)
        return [write for _ in items], None

    def check_batch(self, branches):
        return None

    def next_token_nll(self, branch, write=None, tag=None):
        return float(len(branch.targets))


class CommonCapBindingTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.study = fixture = StudyFixture(Path(temporary.name))
        self.design = design = fixture.design_record
        design["roster"] = [design["roster"][0], design["roster"][3]]
        self.packing = {"maximum_sequence_length": 64, "maximum_padded_token_loops_per_forward": 512,
                        "head_chunk_size": 8, "pad_token_id": 0, "effective_batch": 1, "microbatch_size": 1,
                        "gradient_clip": None, "snapshot_every": 100}
        letter = {"mode": "letter", "prompt": "{text}\n{options}?", "option_row": "{label}.{choice}",
                  "option_separator": " ", "continuation": " {label}", "labels": list("ABCDEFGHIJ"),
                  "normalization": "sum", "overflow": "error"}
        pair = {"teacher": "letter", "candidate": "letter"}
        formatting = {"version": 1, "formats": {"letter": letter}, "source": {"A": pair, "D": pair},
                      "probe": {"p1": pair, "p3": pair},
                      "outcome": {key: {"candidate": "letter"} for key in ("outcome_small", "outcome_large")},
                      "fidelity_overflow": "error"}
        self.formatter = Formatter(TinyTokenizer(), formatting, self.packing)
        self.full_orders, self.opaque_refs, self.aliases = {}, {}, {}
        design["bindings"]["packing"] = fixture.write(fixture.inputs, "cap_packing", self.packing)
        design["bindings"]["formatting"] = fixture.write(fixture.inputs, "cap_format", formatting)
        contract = fixture.write(fixture.inputs, "cap_role_contract", {"version": 1, "roles": ACCESS_MODES})
        design["bindings"]["execution_isolation"] = contract
        self.contract = contract["sha256"]
        for entry in design["roster"]:
            family = entry["family"]
            native_ref = entry["source_panel"]
            native = {row["id"]: row for row in read_artifact(fixture.inputs, native_ref)["rows"]}
            compiled = candidate_inputs(native, self.formatter, "source", family, with_teachers=False)
            if family == "D":
                entry["order_mode"] = "opaque_alias_v1"
                self.aliases = {key: canonical_digest(["alias", key]) for key in native}
                worker = {alias: {**native[key], "id": alias, "group": alias} for key, alias in self.aliases.items()}
                entry["source_panel"] = fixture.write(fixture.inputs, "cap_worker_d", {"family": family, "rows": list(worker.values())})
                (fixture.inputs / native_ref["path"]).rename(fixture.gold.parent / "cap_native_d.json")
                worker_compiled = candidate_inputs(worker, self.formatter, "source", family, with_teachers=False)
            for job in entry["jobs"]:
                seed = job["seed"]
                order = training_order(compiled, family, seed, MAX_STEPS, self.packing)
                primary = truncate_order(order, FIXED_STEPS)
                if family == "D":
                    order, self.opaque_refs[family, seed] = self.translate(order, compiled, worker_compiled, entry, native_ref)
                    primary, job["opaque_order"] = self.translate(primary, compiled, worker_compiled, entry, native_ref)
                job.update(order_sha256=canonical_digest(primary), padded_token_loops=primary["padded_token_loops"])
                self.full_orders[family, seed] = order
        self.design_sha = canonical_digest(self.design)

    def translate(self, order, compiled, worker_compiled, entry, native_ref):
        translated, replay = translate_opaque_order(order, compiled, self.aliases, worker_compiled, entry["family"],
                                                      order["seed"], len(order["updates"]), self.packing)
        attested = opaque_order_attestation(replay, native_panel_sha256=native_ref["sha256"],
                                            source_panel_sha256=entry["source_panel"]["sha256"],
                                            formatting_sha256=self.design["bindings"]["formatting"]["sha256"],
                                            packing_sha256=self.design["bindings"]["packing"]["sha256"])
        name = f"cap_attest_{order['seed']}_{len(order['updates'])}"
        return translated, self.study.write(self.study.inputs, name, attested)

    def bind(self, orders=None, *, at="2000-01-01T00:00:05Z"):
        return build_binding(self.design, self.design_sha, self.study.inputs, self.formatter, self.packing,
                             self.full_orders if orders is None else orders, self.opaque_refs, bound_at=at)

    def seal(self, binding, *, backend=None):
        fixture = self.study
        original = fixture.capture_record
        capture = {**original, "design_sha256": self.design_sha, "families": {},
                   "selection_access": attestation("selection", self.contract, "cap_capture")}
        for entry in self.design["roster"]:
            family = entry["family"]
            payload = read_artifact(fixture.captures, original["families"][family])
            payload["design_sha256"] = self.design_sha
            if backend is not None:
                row = read_artifact(fixture.inputs, self.design["fidelity"])["rows"][0]
                branch = self.formatter.fidelity(row)
                baseline = backend.next_token_nll(branch)
                payload["fidelity"] = [{"id": row["id"], "tokens": len(branch.targets), "native_nll_sum": baseline,
                                        "controlled_nll_sum": baseline}]
            if family == "D":
                for row in payload["source"]:
                    row["id"] = self.aliases[row["id"]]
            capture["families"][family] = fixture.write(fixture.captures, f"cap_{family}", payload)
        return forecast(self.design, self.design_sha, fixture.inputs, capture, canonical_digest(capture),
                        fixture.captures, "2000-01-01T00:00:10Z", access=attestation("selection", self.contract, "cap_forecast"),
                        common_cap=(binding, canonical_digest(binding)))

    def test_forecast_replays_and_must_precommit_the_same_binding(self):
        binding = self.bind()
        sha = canonical_digest(binding)
        self.assertEqual(binding, self.bind(dict(reversed(list(self.full_orders.items())))))
        sealed = self.seal(binding)
        result = bind_shared_forecast(binding, sha, self.design, self.design_sha, sealed, canonical_digest(sealed))
        self.assertEqual(result["forecast_sha256"], canonical_digest(sealed))
        self.assertEqual(sealed["planned_common_cap_binding_sha256"], sha)
        unbound = {key: value for key, value in sealed.items() if key != "planned_common_cap_binding_sha256"}
        with self.assertRaisesRegex(ValueError, "not sealed with this forecast"):
            bind_shared_forecast(binding, sha, self.design, self.design_sha, unbound, canonical_digest(unbound))
        late = self.bind(at="2000-01-01T00:00:10Z")
        with self.assertRaisesRegex(ValueError, "must predate"):
            bind_shared_forecast(late, canonical_digest(late), self.design, self.design_sha, sealed, canonical_digest(sealed))
        with self.assertRaisesRegex(ValueError, "both primary and common-cap checkpoint"):
            verify_before_prompt_access(None, None, None, sealed, None, None, None, None, None, None, None, None)
        with self.assertRaisesRegex(ValueError, "primary and common-cap score evidence"):
            bind_fits(None, None, None, sealed, None, None, None, None, None)

    def test_incomplete_arm_or_forged_padding_fails_before_forecast(self):
        missing = dict(self.full_orders)
        missing.pop(("D", 29))
        with self.assertRaisesRegex(ValueError, "full schedule roster mismatch"):
            self.bind(missing)
        altered = deepcopy(self.full_orders)
        native = altered["A", 17]
        native["updates"][FIXED_STEPS][0]["padded_token_loops"] += 4
        native["padded_token_loops"] += 4
        with self.assertRaisesRegex(ValueError, "differs from deterministic packing"):
            self.bind(altered)
        altered = deepcopy(self.full_orders)
        tail = altered["D", 17]["updates"]
        tail[FIXED_STEPS:FIXED_STEPS + 2] = tail[FIXED_STEPS:FIXED_STEPS + 2][::-1]
        with self.assertRaisesRegex(ValueError, "translated_order_sha256"):
            self.bind(altered)

    def test_indexed_binding_replays_artifacts_and_rejects_changed_bytes(self):
        jobs = []
        for (family, seed), order in self.full_orders.items():
            ref = self.study.write(self.study.inputs, f"full_worker_order_{family}_{seed}", order)
            row = {"family": family, "seed": seed, "full_order": ref}
            if (family, seed) in self.opaque_refs:
                row["opaque_full_order"] = self.opaque_refs[family, seed]
            jobs.append(row)
        index = {"version": 1, "primary_design_sha256": self.design_sha, "jobs": jobs}
        at = "2000-01-01T00:00:05Z"
        args = self.design, self.design_sha, self.study.inputs, self.formatter, self.packing, index
        self.assertEqual(self.bind(at=at), build_indexed_binding(*args, bound_at=at))
        path = self.study.inputs / jobs[0]["full_order"]["path"]
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            build_indexed_binding(*args, bound_at=at)

    def test_both_runtime_regimes_close_before_prompt_and_gold_release(self):
        studies = self.study
        root = studies.inputs.parent
        primary_fit, cap_fit, primary_scores, cap_scores, outcomes, proxy_root = [root / name for name in
            ("joint_primary_fit", "joint_cap_fit", "joint_primary_scores", "joint_cap_scores", "joint_prompts", "joint_proxies")]
        for folder in (primary_fit, cap_fit, outcomes, proxy_root):
            folder.mkdir()
        registered = studies.write(studies.inputs, "diagnostic_registration", {
            "version": 1, "type": "post_score_outcome_proxy_capture", "registered_at": "2000-01-01T00:00:03Z",
            "outcome_index_sha256": self.design["outcome_index"]["sha256"],
            "formatting_sha256": self.design["bindings"]["formatting"]["sha256"],
            "teacher_formats": {key: "letter" for key in ("outcome_small", "outcome_large")},
            "rotations": [{"id": key, "rotations": [[0, 1], [1, 0]]} for key in ("o1", "o2", "o3")],
        })
        self.design["bindings"]["adapter"] = studies.write(studies.inputs, "diagnostics_adapter", {"outcome_proxy_capture": registered})
        self.design_sha = canonical_digest(self.design)
        binding = self.bind()
        common_cap = binding, canonical_digest(binding)
        backend = JointFixtureBackend(self.packing)
        forecast = self.seal(binding, backend=backend)
        forecast_sha = canonical_digest(forecast)
        design_file = studies.inputs / "joint_design.json"
        forecast_file = studies.captures / "joint_forecast.json"
        binding_file = studies.inputs / "joint_cap_binding.json"
        publish(design_file, self.design)
        publish(forecast_file, forecast)
        publish(binding_file, binding)
        cli = ["--design", str(design_file), "--design-sha256", self.design_sha, "--inputs-root", str(studies.inputs),
               "--forecast", str(forecast_file), "--forecast-sha256", forecast_sha,
               "--common-cap-binding", str(binding_file), "--common-cap-binding-sha256", common_cap[1],
               "--fit-root", str(primary_fit), "--cap-fit-root", str(cap_fit)]
        public = (self.design, self.design_sha, studies.inputs, forecast, forecast_sha)
        sealing = (self.design, self.design_sha, forecast, forecast_sha)
        for (family, seed), full in self.full_orders.items():
            ref = studies.write(primary_fit, f"primary_{family}_{seed}", truncate_order(full, FIXED_STEPS))
            fit(backend, self.formatter, *public, family, seed, primary_fit, ref,
                access=attestation("fitting", self.contract, f"primary_{family}_{seed}"))
        primary_seal = seal_checkpoints(*sealing, primary_fit, self.contract, utc_now())
        scoring_access = attestation("scoring", self.contract, "joint_score_fixture")
        with patch("source_policy.ouro_score.load_outcome_panel", side_effect=AssertionError("early prompt access")):
            with self.assertRaisesRegex(ValueError, "both primary and common-cap checkpoint seals"):
                score(backend, self.formatter, *public, primary_seal, canonical_digest(primary_seal), "A", 17,
                      primary_fit, outcomes, primary_scores, access=scoring_access, common_cap=common_cap, cap_fit_root=cap_fit)
            with self.assertRaises(FileNotFoundError):
                seal_joint_checkpoints(*sealing, primary_fit, cap_fit, self.contract, utc_now(), common_cap)
        for (family, seed), full in self.full_orders.items():
            prefix, _ = prefix_under_cap(full, binding["plan"]["allocation"])
            full_ref = studies.write(cap_fit, f"full_{family}_{seed}", full)
            order_ref = studies.write(cap_fit, f"cap_{family}_{seed}", prefix)
            fit(backend, self.formatter, *public, family, seed, cap_fit, order_ref,
                access=attestation("fitting", self.contract, f"cap_{family}_{seed}"), common_cap=common_cap, full_order_ref=full_ref)
        joint_file = root / "joint_checkpoints.json"
        when = utc_now()
        with patch("source_policy.ouro_runtime.runtime_settings", return_value=(self.formatter.formatting, self.packing, {})):
            with redirect_stdout(StringIO()) as stdout:
                ouro_runtime.main(["seal-checkpoints", *cli, "--at", when, "--output", str(joint_file)])
        joint_sha = stdout.getvalue().strip()
        joint = read_json(joint_file, joint_sha)
        self.assertEqual({key: len(item["checkpoints"]) for key, item in joint["regimes"].items()}, {"primary": 4, "common_cap": 4})
        with patch("source_policy.ouro_score.load_outcome_panel", side_effect=AssertionError("early prompt access")):
            missing = deepcopy(joint)
            missing["regimes"]["common_cap"]["checkpoints"].pop()
            with self.assertRaisesRegex(ValueError, "joint checkpoint seal differs"):
                score(backend, self.formatter, *public, missing, canonical_digest(missing), "A", 17,
                      primary_fit, outcomes, primary_scores, access=scoring_access, common_cap=common_cap, cap_fit_root=cap_fit)
        publish(outcomes / self.design["outcome"]["path"], studies.outcome)
        indices = {}
        for regime, score_root in (("primary", primary_scores), ("common_cap", cap_scores)):
            for family, seed in self.full_orders:
                score(backend, self.formatter, *public, joint, joint_sha, family, seed, primary_fit, outcomes, score_root,
                      access=scoring_access, common_cap=common_cap, cap_fit_root=cap_fit, regime=regime)
            indices[regime] = score_index(self.design, self.design_sha, forecast_sha, joint_sha, score_root, regime=regime)
        primary_index, cap_index = indices["primary"], indices["common_cap"]
        now = datetime.now(timezone.utc)

        def phase(seconds):
            return (now + timedelta(seconds=seconds)).isoformat(timespec="microseconds").replace("+00:00", "Z")

        primary_index_path = root / "joint_primary_index.json"
        cap_index_path = root / "joint_cap_index.json"
        primary_index_sha = publish(primary_index_path, primary_index)
        cap_index_sha = publish(cap_index_path, cap_index)
        access_path = root / "diagnostic_access.json"
        access_sha = publish(access_path, scoring_access)
        with patch("source_policy.ouro_runtime.runtime_settings", return_value=(self.formatter.formatting, self.packing, {})), \
                patch("source_policy.ouro_runtime.load_backend", return_value=(backend, self.formatter)), \
                patch("source_policy.ouro_runtime.utc_now", side_effect=[phase(1), phase(2)]):
            with redirect_stdout(StringIO()) as stdout:
                ouro_runtime.main(["capture-outcome-proxies", *cli, "--checkpoint-seal", str(joint_file),
                                   "--checkpoint-seal-sha256", joint_sha, "--model-dir", str(root),
                                   "--read-checkpoint", str(root / "unused"), "--access", str(access_path),
                                   "--access-sha256", access_sha, "--outcome-root", str(outcomes),
                                   "--score-root", str(primary_scores), "--score-index", str(primary_index_path),
                                   "--score-index-sha256", primary_index_sha, "--cap-score-root", str(cap_scores),
                                   "--cap-score-index", str(cap_index_path), "--cap-score-index-sha256", cap_index_sha,
                                   "--output", str(proxy_root)])
        proxy_path = proxy_root / "OUTCOME_PROXY_INDEX.json"
        proxy_sha = stdout.getvalue().strip()
        proxy_index = read_json(proxy_path, proxy_sha)
        proxy_evidence = proxy_index, proxy_sha, proxy_root
        self.assertEqual(read_artifact(proxy_root, proxy_index["work"])["teacher"]["forward_calls"], 6)
        blind = (*public, primary_index, canonical_digest(primary_index), primary_fit)
        proofs = {"checkpoint_seal": joint, "checkpoint_seal_sha": joint_sha, "score_root": primary_scores,
                  "common_cap": common_cap, "cap_fit_root": cap_fit, "cap_score_root": cap_scores,
                  "cap_score_index": (cap_index, canonical_digest(cap_index))}
        gate, choices, panel, protocols = bind_fits(*blind, phase(3), **proofs)
        self.assertEqual(set(choices), {"primary", "common_cap"})
        with patch("source_policy.outcomes.sealed_gold", side_effect=AssertionError("early gold access")):
            swapped = {**proofs, "cap_score_index": (primary_index, canonical_digest(primary_index))}
            with self.assertRaisesRegex(ValueError, "blind score index differs"):
                analyze(*blind, gate, canonical_digest(gate), studies.gold, phase(4), **swapped)
            with self.assertRaisesRegex(ValueError, "requires its registered outcome proxy evidence"):
                analyze(*blind, gate, canonical_digest(gate), studies.gold, phase(4), **proofs)
            too_early = {**proxy_index, "started_at": forecast["sealed_at"]}
            with self.assertRaisesRegex(ValueError, "predates complete scoring"):
                bind_outcome_proxy_gate(gate, *blind, proofs, (too_early, canonical_digest(too_early), proxy_root))
        gate, _ = bind_outcome_proxy_gate(gate, *blind, proofs, proxy_evidence)
        result = analyze(*blind, gate, canonical_digest(gate), studies.gold, phase(4), outcome_proxy_evidence=proxy_evidence,
                         **proofs)
        self.assertIn("primary_finite_vs_preservation", result)
        cap = result["common_cap_sensitivity"]
        self.assertIn("secondary_finite_vs_preservation", cap)
        self.assertNotIn("primary_finite_vs_preservation", cap)
        self.assertEqual(cap["fitted_diagnostics"]["D"][0]["common_cap_allocation"], binding["plan"]["allocation"])
        self.assertEqual(len(result["source_choice_error_budget"]["pairs"]), 1)
        self.assertEqual(len(cap["source_choice_error_budget"]["pairs"]), 1)
        gate_path = root / "joint_gold_gate.json"
        report_path = root / "joint_result.json"
        gate_sha = publish(gate_path, gate)
        with redirect_stdout(StringIO()) as stdout:
            source_policy_main(["analyze", *cli, "--checkpoint-seal", str(joint_file), "--checkpoint-seal-sha256", joint_sha,
                                "--score-root", str(primary_scores), "--score-index", str(primary_index_path),
                                "--score-index-sha256", primary_index_sha, "--cap-score-root", str(cap_scores),
                                "--cap-score-index", str(cap_index_path), "--cap-score-index-sha256", cap_index_sha,
                                "--outcome-proxy-index", str(proxy_path), "--outcome-proxy-index-sha256", proxy_sha,
                                "--outcome-proxy-root", str(proxy_root),
                                "--gate", str(gate_path), "--gate-sha256", gate_sha, "--private-gold", str(studies.gold),
                                "--at", result["unsealed_at"], "--output", str(report_path)])
        self.assertEqual(read_json(report_path, stdout.getvalue().strip()), result)
