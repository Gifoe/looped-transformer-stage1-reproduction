"""Release the completed TASK-24 lane to the signed TASK-26 queue."""
import json
import os
from pathlib import Path
import sys

root=Path(__file__).resolve().parent
project=root.parent
task=project/"stage3_strong_baselines_2026"
if sys.argv[1:]==["ouro-1.4b"] and (task/"HANDOFF_ARMED.json").is_file():
    done=root/"ouro-1.4b-thinking/one_shot_em/COMPLETE.json"
    if not done.is_file():
        raise RuntimeError("TASK-26 handoff requires the complete Thinking EM receipt")
    marker=task/"TASK24_HANDOFF.json"
    temp=marker.with_suffix(".tmp")
    temp.write_text(json.dumps({"previous_queue":"TASK-24","next_queue":"TASK-26","expected_exit":75,
                                "one_shot_em_complete":str(done)})+"\n",encoding="utf-8")
    temp.replace(marker)
    raise SystemExit(75)
os.execv(sys.executable,[sys.executable,"-B","-u",str(root/"core5_native_task24_impl.py"),*sys.argv[1:]])
