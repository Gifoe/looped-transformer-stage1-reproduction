"""Fetch official LogiQA test (651 logical reasoning Qs) directly from GitHub."""
import json, urllib.request
from pathlib import Path

out = Path("/root/autodl-tmp/icml_v6/data_cache/logiqa_test.json")
if out.exists():
    print("logiqa already cached")
    raise SystemExit(0)

url = "https://raw.githubusercontent.com/lgw863/LogiQA-dataset/master/Test.txt"
txt = urllib.request.urlopen(url, timeout=30).read().decode("utf-8", errors="replace")
blocks = [b.strip().splitlines() for b in txt.strip().split("\n\n") if b.strip()]
rows = []
for i, lines in enumerate(blocks):
    lines = [l.strip() for l in lines if l.strip()]
    if len(lines) < 7:
        continue
    ans = lines[0].lower()
    if ans not in ("a", "b", "c", "d"):
        continue
    ctx = lines[1]
    q = lines[2]
    opts = []
    for l in lines[3:7]:
        if len(l) > 2 and l[0] in "ABCD" and l[1] in ".)":
            opts.append(l[2:].strip())
        else:
            opts.append(l.strip())
    rows.append({"id": f"logiqa_{i}", "question": f"{ctx}\n{q}", "options": opts, "gold": ord(ans) - ord("a")})
out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
print(f"[OK] logiqa_test.json saved: {len(rows)} items")
