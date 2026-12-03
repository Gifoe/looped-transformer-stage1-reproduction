"""Fixed synthetic question pool. No benchmark examples or answer labels are used."""
from collections import Counter
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

SEED = 20261202
FAMILIES = ("arith_multistep", "algebra_symbolic", "logic_multihop", "code_trace")


def canonical(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def question(family, index, rng):
    a, b, c = [rng.randrange(7, 65) for _ in range(3)]
    pct = rng.choice((12, 18, 24, 32, 36, 44))
    power = rng.randrange(2, 6)
    variant = index % 4
    if family == "arith_multistep":
        return (
            f"A tile depot sets out {a} crates with {b} tiles each, loses {c} tiles, and allocates {pct}% of the rest to an apprentice. How many tiles remain unallocated?",
            f"An instrument shop marks up a part originally priced at {a} credits by {pct}%, then applies a rebate of {b}% and a {c}-credit handling fee. What is the final price?",
            f"A counter starts at {a}. Triple it, subtract {b}, divide by {power}, and add {c}. Then reverse the process on the result with the final addend omitted. What value do you obtain?",
            f"A loom used {a} identical rolls and another loom used {b}. A storage rack supplied both looms and still held {c} units afterward. If each roll is {power} units long and {pct}% of the original stock remains elsewhere, how many units were originally stocked?",
        )[variant]
    if family == "algebra_symbolic":
        return (
            rf"Expand $({a}x-{b})^2(x+{c})$ and collect like powers.",
            rf"Factor $x^3+({a}+{b}-{c})x^2+({a} {b}-{c}({a}+{b}))x-{a} {b} {c}$ over the integers. For juxtaposed integer factors in the coefficients, take their products.",
            rf"Evaluate $\sum_{{j=1}}^{{{a}}} ({b}j^2-{c}j+{power})$ using finite-sum identities.",
            rf"For $m={a + b}$, reduce $({a}^{power}+{b}^{power+1})({c}-{a})$ modulo $m$ and return the least nonnegative residue.",
        )[variant]
    if family == "logic_multihop":
        labels = ["vrev" + "".join(rng.choices("bcdfghjklmnpqrstvwxz", k=8)) for _ in range(power+2)]
        assert len(set(labels)) == len(labels)
        chain = [f"{x} precedes {y}" for x, y in zip(labels[:-1], labels[1:], strict=True)]
        rng.shuffle(chain)
        return ("In the following precedence system the relation is strict and transitive. "
                + "; ".join(chain)
                + f". Between {labels[0]} and {labels[-1]}, which precedes the other, and which labels must come strictly between them?")
    if family == "code_trace":
        n = rng.randrange(3, 7)
        return (f"Trace this pseudocode, where mod is the nonnegative remainder. What are (s, t) after the loop?\n"
                f"s := {a}; t := {b}\nfor i from 1 to {n} inclusive:\n"
                f"  if (s+t+i) mod {power} is 0: t := t + s - i\n"
                f"  else: t := t - i\n  s := (s + 2*t + {c}) mod {a+b+7}")


def build():
    rng = random.Random(SEED)
    splits = {}
    for split, per in (("train", 32), ("val", 16)):
        rows = []
        for family in FAMILIES:
            for i in range(per):
                body = question(family, i, rng)
                rows.append({"id": f"task22-{split}-{family}-{i:02d}", "family": family,
                             "prompt": f"Problem: {body}\nSolve step by step.\nSolution:"})
        assert Counter(row["family"] for row in rows) == dict.fromkeys(FAMILIES, per)
        splits[split] = rows
    keys = [canonical(row["prompt"]) for rows in splits.values() for row in rows]
    assert len(set(keys)) == len(keys) == 192
    return {"seed": SEED, "answer_labels": False, **splits}


def strings(blob):
    if isinstance(blob, str):
        yield blob
    elif isinstance(blob, dict):
        for b in blob.values():
            yield from strings(b)
    elif isinstance(blob, list):
        for b in blob:
            yield from strings(b)


def verify(data, sources):
    train = [r for split in ("train", "val") for r in data[split]]
    keys = {canonical(r["prompt"]) for r in train}
    keys |= {canonical(r["prompt"].removeprefix("Problem: ").removesuffix("\nSolve step by step.\nSolution:"))
             for r in train}
    checks = {}
    for path in sorted(set(sources)):
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf8") as stream:
                archive = [json.loads(line) for line in stream]
        else:
            archive = json.loads(path.read_text(encoding="utf8"))
        hits = sum(canonical(text) in keys for text in strings(archive))
        checks[str(path)] = {"matched_normalized_texts": hits,
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        assert not hits, path
    return {"checked_files": len(checks), "exact_normalized_intersections": 0, "source_checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = (json.dumps(build(), ensure_ascii=False, indent=2) + "\n").encode("utf8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    print(hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
