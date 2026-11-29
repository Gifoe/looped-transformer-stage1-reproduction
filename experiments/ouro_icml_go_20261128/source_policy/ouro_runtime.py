"""Run signed Ouro captures, preflight a training order, or fit a registered seed."""

import argparse
import os
from pathlib import Path

import torch

from .common_cap_binding import build_indexed_binding
from .custody import access_attestation, access_contract, disjoint_roots, score_index, scoring_entries, seal_checkpoints, seal_joint_checkpoints
from .forecast import lock_config, public_panels, validate_roster
from .observables import number, require, schema
from .outcome_proxy_evidence import diagnostic_registration
from .outcomes import bind_fits
from .ouro_capture import candidate_inputs, capture
from .ouro_fit import exclusive, fit, read_or_publish, training_order, utc_now
from .ouro_model import (
    MASK_SHA, MODEL_REVISION, MODEL_SHA, READ_AXIS_SHA, Formatter, OuroRankOne,
    load_ouro, validate_packing, verify_ouro_archive, verify_tokenizer_archive,
)
from .ouro_score import score, verify_before_prompt_access
from .sealing import canonical_digest, publish, read_artifact, read_json


def runtime_settings(design, inputs_root):
    lock_config(design, inputs_root)
    refs = design["bindings"]
    formatting = read_artifact(inputs_root, refs["formatting"])
    packing = validate_packing(read_artifact(inputs_root, refs["packing"]))
    settings = read_artifact(inputs_root, refs["adapter"])
    fields = "version model_revision environment finite_difference_epsilon"
    if isinstance(settings, dict) and "outcome_proxy_capture" in settings:
        fields += " outcome_proxy_capture"
    schema(settings, fields, "adapter execution settings")
    require(settings["version"] == 1 and settings["model_revision"] == MODEL_REVISION,
            "model revision differs from the pinned Ouro archive")
    environment = schema(settings["environment"], "torch transformers device dtype attention", "runtime environment")
    require(environment["transformers"] == "4.55.4", "the archived Ouro adapter requires Transformers 4.55.4")
    epsilon = number(settings["finite_difference_epsilon"], "finite-difference epsilon")
    require(0 < epsilon < 1, "finite-difference epsilon must lie strictly inside the deployed dose")
    return formatting, packing, settings


def check_padding(tokenizer, packing):
    expected = tokenizer.pad_token_id
    if expected is None:
        expected = tokenizer.eos_token_id
    require(packing["pad_token_id"] == expected, "packing uses a different padding token from the archive")


def deterministic_environment(settings):
    device = torch.device(settings["device"])
    if device.type == "cuda":
        required = ":4096:8"
        actual = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", required)
        require(actual == required, "CUBLAS workspace differs from deterministic runtime")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def load_backend(args, design, formatting, packing, settings):
    deterministic_environment(settings["environment"])
    model, tokenizer, read = load_ouro(args.model_dir, args.read_checkpoint, design["model"], settings["environment"])
    check_padding(tokenizer, packing)
    return OuroRankOne(model, read, packing), Formatter(tokenizer, formatting, packing)


def capture_proxies(args, public, seal, common_cap, formatting, packing, settings, access):
    from .outcome_proxy_capture import capture_outcome_proxies

    design, design_sha, inputs_root, forecast, forecast_sha = public
    registration = diagnostic_registration(design, inputs_root)
    require(registration is not None, "outcome proxy capture requires preregistered diagnostic settings")
    joint = "planned_common_cap_binding_sha256" in forecast
    cap_options = (args.cap_score_root, args.cap_score_index, args.cap_score_index_sha256)
    require((joint and common_cap is not None and all(value is not None for value in cap_options)) or
            (not joint and common_cap is None and all(value is None for value in cap_options)),
            "outcome proxy capture requires every planned blind score index")
    indices = {"primary": args.score_index_sha256}
    roots = [inputs_root, args.fit_root, args.score_root, args.outcome_root, args.output]
    joint_arguments = {}
    if joint:
        cap_index = read_json(args.cap_score_index, args.cap_score_index_sha256)
        indices["common_cap"] = args.cap_score_index_sha256
        roots.extend((args.cap_fit_root, args.cap_score_root))
        joint_arguments = {"common_cap": common_cap, "cap_fit_root": args.cap_fit_root, "cap_score_root": args.cap_score_root,
                           "cap_score_index": (cap_index, args.cap_score_index_sha256)}
    disjoint_roots(*roots)
    index = read_json(args.score_index, args.score_index_sha256)
    start = utc_now()
    bind_fits(*public, index, args.score_index_sha256, args.fit_root, start, checkpoint_seal=seal,
              checkpoint_seal_sha=args.checkpoint_seal_sha256, score_root=args.score_root, **joint_arguments)
    args.output.mkdir(exist_ok=True)
    with exclusive(args.output / ".worker.lock"):
        output_index = args.output / "OUTCOME_PROXY_INDEX.json"
        if output_index.exists():
            raise FileExistsError("outcome proxy capture already has a published index")
        backend, formatter = load_backend(args, design, formatting, packing, settings)
        families = [entry["family"] for entry in design["roster"]]
        factors = {}

        def publish_family(family, rows, _):
            factors[family] = read_or_publish(args.output, f"proxy_{canonical_digest(family)[:24]}.json", rows)

        _, work = capture_outcome_proxies(backend, formatter, *public, families, index, args.score_index_sha256,
                                             args.fit_root, seal, args.checkpoint_seal_sha256, args.score_root,
                                             args.outcome_root, access=access, started_at=start, measure_work=True,
                                             on_family=publish_family, **joint_arguments)
        require(list(factors) == families, "outcome proxy capture lacks a complete ordered publication")
        charge = read_or_publish(args.output, "OUTCOME_PROXY_WORK.json", work)
        record = {"version": 1, "type": "outcome_proxy_index", "design_sha256": design_sha,
                  "forecast_sha256": forecast_sha, "checkpoint_seal_sha256": args.checkpoint_seal_sha256,
                  "outcome_index_sha256": design["outcome_index"]["sha256"], "score_index_sha256": indices,
                  "registration_sha256": registration["sha256"], "started_at": start, "sealed_at": utc_now(),
                  "families": factors, "work": charge, "access": access}
        print(publish(output_index, record))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("archive-check")
    check.add_argument("--model-dir", type=Path, required=True)
    check.add_argument("--read-checkpoint", type=Path, required=True)
    workers = {"plan-order": "selection", "plan-common-cap": "selection", "capture": "selection", "fit": "fitting",
               "score": "scoring", "capture-outcome-proxies": "scoring"}
    for name in ("plan-order", "plan-common-cap", "capture", "fit", "seal-checkpoints", "score", "score-index", "capture-outcome-proxies"):
        command = commands.add_parser(name)
        command.add_argument("--design", type=Path, required=True)
        command.add_argument("--design-sha256", required=True)
        command.add_argument("--inputs-root", type=Path, required=True)
        if name in workers:
            command.add_argument("--model-dir", type=Path, required=True)
            command.add_argument("--access", type=Path, required=True)
            command.add_argument("--access-sha256", required=True)
        if name in ("capture", "fit", "score", "capture-outcome-proxies"):
            command.add_argument("--read-checkpoint", type=Path, required=True)
        if name in ("plan-order", "fit", "score"):
            command.add_argument("--family", required=True)
            command.add_argument("--seed", type=int, required=True)
        if name in ("plan-order", "plan-common-cap", "capture", "seal-checkpoints", "score-index", "capture-outcome-proxies"):
            command.add_argument("--output", type=Path, required=True)
        if name not in ("plan-order", "plan-common-cap", "capture"):
            command.add_argument("--forecast", type=Path, required=True)
            command.add_argument("--forecast-sha256", required=True)
            command.add_argument("--fit-root", type=Path, required=True)
            command.add_argument("--cap-fit-root", type=Path)
            command.add_argument("--common-cap-binding", type=Path)
            command.add_argument("--common-cap-binding-sha256")
        if name in ("fit", "score", "score-index"):
            command.add_argument("--regime", choices=("primary", "common_cap"), default="primary")
        if name == "seal-checkpoints":
            command.add_argument("--at", required=True, help="Independently attested global checkpoint seal time")
        if name in ("score", "score-index", "capture-outcome-proxies"):
            command.add_argument("--checkpoint-seal", type=Path, required=True)
            command.add_argument("--checkpoint-seal-sha256", required=True)
            command.add_argument("--score-root", type=Path, required=True)
        if name in ("score", "capture-outcome-proxies"):
            command.add_argument("--outcome-root", type=Path, required=True)
        if name == "capture-outcome-proxies":
            command.add_argument("--score-index", type=Path, required=True)
            command.add_argument("--score-index-sha256", required=True)
            command.add_argument("--cap-score-index", type=Path)
            command.add_argument("--cap-score-index-sha256")
            command.add_argument("--cap-score-root", type=Path)
        if name == "fit":
            command.add_argument("--order-path", required=True, help="Relative to the fit root")
            command.add_argument("--order-sha256", required=True)
            command.add_argument("--full-order-path", help="1,680-step order relative to the common-cap fit root")
            command.add_argument("--full-order-sha256")
        if name == "plan-common-cap":
            command.add_argument("--full-order-index", type=Path, required=True)
            command.add_argument("--full-order-index-sha256", required=True)
            command.add_argument("--at", required=True, help="Independently attested binding time")
    args = parser.parse_args(argv)
    if args.command == "archive-check":
        verify_ouro_archive(args.model_dir, args.read_checkpoint)
        print(f"model={MODEL_SHA}\nread_axis={READ_AXIS_SHA}\nmask={MASK_SHA}")
        return
    design = read_json(args.design, args.design_sha256)
    formatting, packing, settings = runtime_settings(design, args.inputs_root)
    contract = access_contract(design, args.inputs_root)
    require(contract is not None, "live Ouro requires the signed execution-isolation contract")
    access = None
    if args.command in workers:
        access = read_json(args.access, args.access_sha256)
        access_attestation(access, workers[args.command], contract)
    if args.command in ("plan-order", "plan-common-cap"):
        import transformers

        approved = {entry["family"]: entry for entry in design["roster"]}
        verify_tokenizer_archive(args.model_dir)
        require(transformers.__version__ == settings["environment"]["transformers"],
                "the tokenizer runtime differs from the signed environment")
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        check_padding(tokenizer, packing)
        formatter = Formatter(tokenizer, formatting, packing)
        if args.command == "plan-common-cap":
            index = read_json(args.full_order_index, args.full_order_index_sha256)
            record = build_indexed_binding(design, args.design_sha256, args.inputs_root, formatter, packing, index,
                                           bound_at=args.at)
            print(publish(args.output, record))
            return
        require(args.family in approved, "training order family absent from the input draft")
        require("order_mode" not in approved[args.family],
                "opaque schedules must be translated and attested under custody, not sorted by worker IDs")
        jobs = {job["seed"]: job for job in approved[args.family]["jobs"]}
        require(args.seed in jobs, "training order seed absent from the input draft")
        panels = dict(validate_roster(design, args.inputs_root, design["recipe"], set(), set(), only_family=args.family))
        compiled = candidate_inputs(panels[args.family], formatter, "source", args.family, with_teachers=False)
        order = training_order(compiled, args.family, args.seed, jobs[args.seed]["steps"], packing)
        print(f"sha256={publish(args.output, order)} padded_token_loops={order['padded_token_loops']}")
    elif args.command == "capture":
        disjoint_roots(args.inputs_root, args.output)
        panels = public_panels(design, args.inputs_root)
        backend, formatter = load_backend(args, design, formatting, packing, settings)
        ref = capture(backend, formatter, design, args.design_sha256, args.inputs_root, args.output,
                      settings["finite_difference_epsilon"], panels=panels, access=access)
        print(ref["sha256"])
    else:
        forecast = read_json(args.forecast, args.forecast_sha256)
        public = (design, args.design_sha256, args.inputs_root, forecast, args.forecast_sha256)
        common_cap = None
        present = (args.cap_fit_root, args.common_cap_binding, args.common_cap_binding_sha256)
        if any(value is not None for value in present):
            require(all(value is not None for value in present), "common-cap access requires both fit roots and the binding digest")
            disjoint_roots(args.inputs_root, args.fit_root, args.cap_fit_root)
            common_cap = read_json(args.common_cap_binding, args.common_cap_binding_sha256), args.common_cap_binding_sha256
        joint = "planned_common_cap_binding_sha256" in forecast
        if args.command == "fit":
            require(forecast["design_sha256"] == args.design_sha256, "fit forecast design mismatch")
            disjoint_roots(args.inputs_root, args.fit_root)
            full = (args.full_order_path, args.full_order_sha256)
            full_ref = None
            fit_root = args.fit_root
            if args.regime == "common_cap":
                require(joint and common_cap is not None and all(value is not None for value in full),
                        "common-cap fitting requires the sealed binding and 1,680-step order")
                fit_root = args.cap_fit_root
                full_ref = {"path": full[0], "sha256": full[1]}
            else:
                require(common_cap is None and all(value is None for value in full),
                        "primary fitting uses only the primary order and fit root")
            backend, formatter = load_backend(args, design, formatting, packing, settings)
            order_ref = {"path": args.order_path, "sha256": args.order_sha256}
            ref = fit(backend, formatter, *public, args.family, args.seed, fit_root, order_ref, access=access,
                      common_cap=common_cap, full_order_ref=full_ref)
            print(f"{ref['path']} {ref['sha256']}")
        elif args.command == "seal-checkpoints":
            require(joint == (common_cap is not None), "checkpoint seal must cover every forecast regime")
            if joint:
                seal = seal_joint_checkpoints(design, args.design_sha256, forecast, args.forecast_sha256, args.fit_root,
                                              args.cap_fit_root, contract, args.at, common_cap)
            else:
                seal = seal_checkpoints(design, args.design_sha256, forecast, args.forecast_sha256, args.fit_root, contract, args.at)
            print(publish(args.output, seal))
        else:
            seal = read_json(args.checkpoint_seal, args.checkpoint_seal_sha256)
            if args.command == "capture-outcome-proxies":
                capture_proxies(args, public, seal, common_cap, formatting, packing, settings, access)
                return
            scope = {"common_cap": common_cap, "cap_fit_root": args.cap_fit_root, "regime": args.regime}
            if args.command == "score-index":
                roots = (args.fit_root,) if args.cap_fit_root is None else (args.fit_root, args.cap_fit_root)
                disjoint_roots(args.inputs_root, *roots, args.score_root)
                entries = scoring_entries(seal, design, args.design_sha256, forecast, args.forecast_sha256, args.fit_root,
                                          contract, common_cap=common_cap, cap_fit_root=args.cap_fit_root)
                require(args.regime in entries, "requested score index regime is absent from the checkpoint seal")
                index = score_index(design, args.design_sha256, args.forecast_sha256, args.checkpoint_seal_sha256,
                                    args.score_root, regime=args.regime if joint else None)
                print(publish(args.output, index))
            else:
                started = utc_now()
                verify_before_prompt_access(*public, seal, args.checkpoint_seal_sha256, args.fit_root, args.outcome_root,
                                            args.score_root, access, started, **scope)
                backend, formatter = load_backend(args, design, formatting, packing, settings)
                ref = score(backend, formatter, *public, seal, args.checkpoint_seal_sha256, args.family, args.seed,
                            args.fit_root, args.outcome_root, args.score_root, access=access, started_at=started, **scope)
                print(f"{ref['path']} {ref['sha256']}")


if __name__ == "__main__":
    main()
