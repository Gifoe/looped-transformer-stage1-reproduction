"""Background multi-threaded HF model prefetcher into /dev/shm/hf_cache while GPU runs Waves 1-3.
Waits until v6_setup_cache.py finishes Ouro-1.4B, then prefetches Qwen2.5-1.5B, Ouro-2.6B, Qwen2.5-7B, and Llama-3.1-8B
using 8 parallel workers per repo (saturating SeetaCloud network bandwidth while GPU stays 100% busy!).
"""
import os
import subprocess
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HOME"] = "/dev/shm/hf_cache"
from huggingface_hub import snapshot_download

REPOS = [
    ("Qwen/Qwen2.5-1.5B", ["*.safetensors", "*.json", "tokenizer*", "vocab*", "merges*"]),
    ("ByteDance/Ouro-2.6B", ["*.safetensors", "*.json", "*.py", "tokenizer*", "vocab*", "merges*"]),
    ("Qwen/Qwen2.5-7B", ["*.safetensors", "*.json", "tokenizer*", "vocab*", "merges*"]),
    ("NousResearch/Meta-Llama-3.1-8B", ["*.safetensors", "*.json", "tokenizer*", "*.model"]),
]

def wait_for_setup():
    while True:
        r = subprocess.run(["pgrep", "-f", "v6_setup_cache.py"], capture_output=True)
        if r.returncode != 0:
            break
        time.sleep(5)

def main():
    print("Waiting for v6_setup_cache.py (Ouro-1.4B) to finish...", flush=True)
    wait_for_setup()
    print("Ouro-1.4B ready! Starting parallel model prefetch into /dev/shm/hf_cache...", flush=True)
    for repo, patterns in REPOS:
        t0 = time.perf_counter()
        try:
            p = snapshot_download(repo_id=repo, allow_patterns=patterns, max_workers=8)
            print(f"  [PREFETCH OK] {repo:32s} in {time.perf_counter()-t0:.1f}s -> {p}", flush=True)
        except Exception as e:
            print(f"  [PREFETCH ERR] {repo:32s}: {e}", flush=True)
    print("ALL_MODELS_PREFETCHED", flush=True)

if __name__ == "__main__":
    main()
