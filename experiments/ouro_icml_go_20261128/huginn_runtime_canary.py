"""Exercise the archived Huginn cache and receiver on a small random model."""

from argparse import Namespace
import json
from pathlib import Path
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM


class SyntheticTokenizer:
    eos_token_id = 1

    def decode(self, ids, skip_special_tokens=True):
        return ' '.join(f'<{value}>' for value in ids)


@torch.inference_mode()
def main():
    package = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(package))
    from run_huginn_confirmation import import_scorer

    legacy, decoder, _ = import_scorer()
    torch.cuda.set_per_process_memory_fraction(.05, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(517)
    config = AutoConfig.from_pretrained(
        package / 'assets/tokenizer', local_files_only=True, trust_remote_code=True,
        n_embd=64, n_heads=4, num_key_value_heads=4, head_dim=16,
        n_layers=8, block_size=96, vocab_size=256,
        padded_vocab_size=256, padding_multiple=32, intermediate_size=128,
        bos_token_id=0, eos_token_id=1, pad_token_id=2,
    )
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True).to('cuda', torch.bfloat16).eval()
    items = [Namespace(ids=[17, 91, 36, 57, 95, 79], key='synthetic-A', gold='A', choices=4),
             Namespace(ids=[16, 49, 71, 64, 56, 77], key='synthetic-B', gold='D', choices=4)]
    axis = torch.arange(1, 65, device='cuda', dtype=torch.float32)
    write = axis / torch.linalg.vector_norm(axis)

    def control(h):
        return 0.1 * h[:, :1] * write

    receipts = {}
    for name, controller in [('native', None), ('nonzero_write', control)]:
        tokenizer = SyntheticTokenizer()
        direct, direct_cost = legacy.generation_shard(decoder, model, tokenizer, items, 4, controller, 197, 'dynamic')
        static, static_cost = legacy.generation_shard(decoder, model, tokenizer, items, 4, controller, 197, 'static')
        if direct != static or direct_cost != static_cost:
            raise ValueError(f'Raven cache parity failed in the synthetic {name} check')
        receipts[name] = dict(cache_parity=True, **direct_cost)
    print(json.dumps(dict(kind='synthetic_cuda_runtime_check', depth=legacy.DEPTH, device=torch.cuda.get_device_name(),
                          peak_allocated=torch.cuda.max_memory_allocated(), checks=receipts), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
