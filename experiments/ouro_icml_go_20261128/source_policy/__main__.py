"""Seal forecast, blind fits, and score outcomes as three separate stages."""

import argparse
from pathlib import Path

from .forecast import forecast
from .outcomes import analyze, bind_fits, bind_outcome_proxy_gate
from .sealing import implementation_digest, publish, read_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("implementation-digest", help="Print the code digest to register in a design")
    for name in ("forecast", "bind-fits", "analyze"):
        command = commands.add_parser(name)
        command.add_argument("--design", type=Path, required=True)
        command.add_argument("--design-sha256", required=True)
        command.add_argument("--inputs-root", type=Path, required=True)
        command.add_argument("--at", required=True, help="UTC attested stage timestamp")
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--common-cap-binding", type=Path)
        command.add_argument("--common-cap-binding-sha256")
        if name == "forecast":
            command.add_argument("--capture-index", type=Path, required=True)
            command.add_argument("--capture-index-sha256", required=True)
            command.add_argument("--capture-root", type=Path, required=True)
            command.add_argument("--access", type=Path)
            command.add_argument("--access-sha256")
        else:
            command.add_argument("--forecast", type=Path, required=True)
            command.add_argument("--forecast-sha256", required=True)
            command.add_argument("--fit-index", "--score-index", type=Path, required=True)
            command.add_argument("--fit-index-sha256", "--score-index-sha256", required=True)
            command.add_argument("--fit-root", type=Path, required=True)
            command.add_argument("--checkpoint-seal", type=Path)
            command.add_argument("--checkpoint-seal-sha256")
            command.add_argument("--score-root", type=Path)
            command.add_argument("--cap-fit-root", type=Path)
            command.add_argument("--cap-score-root", type=Path)
            command.add_argument("--cap-score-index", type=Path)
            command.add_argument("--cap-score-index-sha256")
            command.add_argument("--outcome-proxy-index", type=Path)
            command.add_argument("--outcome-proxy-index-sha256")
            command.add_argument("--outcome-proxy-root", type=Path)
        if name == "analyze":
            command.add_argument("--gate", type=Path, required=True)
            command.add_argument("--gate-sha256", required=True)
            command.add_argument("--private-gold", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "implementation-digest":
        print(implementation_digest())
        return
    design = read_json(args.design, args.design_sha256)
    public = (design, args.design_sha256, args.inputs_root)
    if (args.common_cap_binding is None) != (args.common_cap_binding_sha256 is None):
        parser.error("provide both --common-cap-binding and --common-cap-binding-sha256")
    common_cap = None if args.common_cap_binding is None else (
        read_json(args.common_cap_binding, args.common_cap_binding_sha256), args.common_cap_binding_sha256)
    if args.command == "forecast":
        capture = read_json(args.capture_index, args.capture_index_sha256)
        if (args.access is None) != (args.access_sha256 is None):
            parser.error("provide both --access and --access-sha256")
        access = None if args.access is None else read_json(args.access, args.access_sha256)
        record = forecast(*public, capture, args.capture_index_sha256, args.capture_root, args.at, access=access,
                          common_cap=common_cap)
    else:
        predictions = read_json(args.forecast, args.forecast_sha256)
        fit_index = read_json(args.fit_index, args.fit_index_sha256)
        blind = (*public, predictions, args.forecast_sha256, fit_index, args.fit_index_sha256, args.fit_root)
        present = [args.checkpoint_seal is not None, args.checkpoint_seal_sha256 is not None, args.score_root is not None]
        if any(present) and not all(present):
            parser.error("provide --checkpoint-seal, --checkpoint-seal-sha256 and --score-root together")
        custody = {}
        if all(present):
            custody = {"checkpoint_seal": read_json(args.checkpoint_seal, args.checkpoint_seal_sha256),
                       "checkpoint_seal_sha": args.checkpoint_seal_sha256, "score_root": args.score_root}
        cap_args = (common_cap, args.cap_fit_root, args.cap_score_root, args.cap_score_index, args.cap_score_index_sha256)
        if any(value is not None for value in cap_args):
            if not all(value is not None for value in cap_args) or not all(present):
                parser.error("joint outcomes require the common-cap binding, both fit and score roots, both score indices and the joint seal")
            cap_index = read_json(args.cap_score_index, args.cap_score_index_sha256)
            custody.update(common_cap=common_cap, cap_fit_root=args.cap_fit_root, cap_score_root=args.cap_score_root,
                           cap_score_index=(cap_index, args.cap_score_index_sha256))
        proxy = None
        options = (args.outcome_proxy_index, args.outcome_proxy_index_sha256, args.outcome_proxy_root)
        if any(value is not None for value in options):
            if not all(value is not None for value in options) or not all(present):
                parser.error("outcome proxy diagnostics require the index, its digest, its root and the isolated score seal")
            proxy = (read_json(options[0], options[1]), options[1], options[2])
        if args.command == "bind-fits":
            record, _, _, _ = bind_fits(*blind, args.at, **custody)
            if proxy is not None:
                record, _ = bind_outcome_proxy_gate(record, *blind, custody, proxy)
        else:
            gate = read_json(args.gate, args.gate_sha256)
            record = analyze(*blind, gate, args.gate_sha256, args.private_gold, args.at,
                             outcome_proxy_evidence=proxy, **custody)
    print(publish(args.output, record))


if __name__ == "__main__":
    main()
