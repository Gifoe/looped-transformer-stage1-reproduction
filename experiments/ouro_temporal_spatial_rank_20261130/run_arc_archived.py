"""ARC encoding and padding recovered verbatim from the historical V4 runner."""

import torch


def encode(tokenizer, rows):
    candidates, result = [], []
    for question, row in enumerate(rows):
        context = f'Question: {row["question"]}\nAnswer:'
        labels = row["choices"]["label"]
        lengths, tokens, work = [], [], []
        prefix = tokenizer.encode(context, add_special_tokens=False)
        for choice, text in enumerate(row["choices"]["text"]):
            joint = tokenizer.encode(context + " " + text, add_special_tokens=False)
            assert joint[:len(prefix)] == prefix
            n = len(joint) - len(prefix)
            assert n > 0 and len(text) > 0
            candidates.append((joint, n, question, choice))
            lengths.append(len(text))
            tokens.append(n)
            work.append(len(joint) - 1)
        result.append(dict(id=row["id"], labels=labels, gold=labels.index(row["answerKey"]),
                           characters=lengths, answer_tokens=tokens, scored_input_tokens=work,
                           scores={}))
    return candidates, result


def pack(items):
    width = max(len(ids) - 1 for ids, *_ in items)
    r, p, target, inp = [], [], [], []
    for i, (ids, n, *_) in enumerate(items):
        r.extend([i] * n)
        p.extend(range(len(ids) - n - 1, len(ids) - 1))
        target.extend(ids[-n:])
        inp.append(ids[:-1] + [0] * (width + 1 - len(ids)))
    return tuple(torch.tensor(a, device="cuda") for a in (inp, r, p, target))
