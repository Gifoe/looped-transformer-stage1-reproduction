"""Reproduce a CPU workload diagnostic on three hashed, existing draft panels."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from tokenizers import Tokenizer

from source_policy.common_cap import plan_common_cap
from source_policy.observables import require
from source_policy.ouro_fit import order_generator_digest, training_order
from source_policy.ouro_model import Formatter
from source_policy.sealing import canonical_digest, publish
from source_policy.workload_audit import audit_work


PROJECT = Path(__file__).resolve().parents[1]
PANELS = {
    "snips": ("native_source_cpu", "0aadb7fed6c46031fa2efc79a0f1cff10cc4c0d8329e52662e328d7aaa9ac3eb",
              "10f79c7b35c54210ab2c43e92b0c00d464764f190a39c5902336f3fc3025bee6"),
    "convabuse": ("six_source_cpu", "0949411e71db1e71eee218fba675f57a3ceb4541392219f9bd9438acc40fc1cd",
                  "583da334f57c75671f2208ac84b55904179f93cfed550e5e6b12537fe0889ac3"),
    "mcscript": ("native_source_cpu", "4fb5eeeca9210da028d0172053b217402766240076c0ba75e616246a4e6fc43e",
                 "949f9fe51be136bf7e5070fb8eb1c1eef220ee2cbb0ff71c8b7a35d37c600a4a"),
}
TOKENIZER_SHA = "fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d"
SEEDS = (8881, 8882)
PACKING = {"maximum_sequence_length": 1024, "maximum_padded_token_loops_per_forward": 16384,
           "effective_batch": 4, "microbatch_size": 2}
TEMPLATE = "{text}\n\n{options}\nAnswer:"


def checked(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"Changed draft input: {path.name}")
    return raw


class IDsTokenizer:
    def __init__(self, raw):
        self.tokenizer = Tokenizer.from_str(raw.decode("utf-8"))

    def encode(self, text, add_special_tokens=False):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids


def readiness(out, common_cap=False):
    reg = PROJECT / "prospective_registry"
    archive = PROJECT / "natural_gate_followup/assets/tokenizer/tokenizer.json"
    spec = {"mode": "continuation", "prompt": TEMPLATE, "option_row": "{label}. {choice}",
            "option_separator": "\n", "continuation": " {choice}", "labels": list("ABCDEFGHIJ"),
            "normalization": "token_mean", "overflow": "error"}
    formats = {family: {"candidate": "complete", "teacher": "complete"} for family in PANELS}
    formatting = {"version": 1, "formats": {"complete": spec}, "source": formats, "probe": formats,
                  "outcome": {family: {"candidate": "complete"} for family in PANELS}, "fidelity_overflow": "error"}
    formatter = Formatter(IDsTokenizer(checked(archive, TOKENIZER_SHA)), formatting, PACKING)
    schedules, input_bindings = [], {}
    for family, (folder, panel_sha, pool_sha) in PANELS.items():
        base = reg / folder
        panel = [json.loads(line) for line in checked(base / "draft_panels" / f"{family}.jsonl", panel_sha).splitlines()]
        selected = {row["id"]: row["doc_group"] for row in panel}
        require(len(panel) == len(selected) == len(set(selected.values())) == 512, "changed draft grouping")
        pool = map(json.loads, checked(base / "blind" / f"{family}.jsonl", pool_sha).splitlines())
        compiled = {}
        for row in pool:
            key = row["id"]
            if key not in selected:
                continue
            require(row["doc_group"] == selected[key] and key not in compiled, "changed source join")
            text = "\n\n".join(row[field] for field in ("instruction", "context", "question") if row[field])
            item = {"id": key, "text": text, "choices": row["options"]}
            compiled[key] = (formatter.candidate(item, "source", family), None)
        require(compiled.keys() == selected.keys(), "source join did not recover every frozen row")
        batch_orders = [training_order(compiled, family, seed, 1680, PACKING) for seed in SEEDS]
        schedules.extend(batch_orders)
        input_bindings[family] = {"panel_sha256": panel_sha, "blind_pool_sha256": pool_sha,
                                  "max_branch_tokens": max(len(branch.tokens) for view, _ in compiled.values()
                                                           for branch in view.branches),
                                  "schedules_sha256": [canonical_digest(order) for order in batch_orders]}
    if common_cap:
        result = plan_common_cap(schedules)
        status = "CPU_EXISTING_DRAFTS_COMMON_CAP_ONLY"
    else:
        result = audit_work(schedules, fixed_steps=840, lower_steps=420, upper_steps=1680)
        status = "CPU_EXISTING_DRAFTS_WORKLOAD_DIAGNOSTIC_ONLY"
    receipt = {"status": status, "result": result,
               "inputs": input_bindings, "formatter": formatting, "packing": PACKING,
               "tokenizer_sha256": TOKENIZER_SHA, "order_generator_sha256": order_generator_digest(),
               "grouping_and_panel_membership_changed": False, "fit_or_forecast_executed": False,
               "use": "Illustrative unsigned formatter and packing. The native-ID draft replay publishes no slots."}
    print(publish(out, receipt))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--common-cap", action="store_true", help="Replay the signed cap calculation on the draft inputs")
    args = cli.parse_args()
    readiness(args.output, args.common_cap)
