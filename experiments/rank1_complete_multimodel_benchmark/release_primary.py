"""Seal a model and priority only after every full paired result is present."""
import csv
import tarfile

from protocol import BENCHMARKS, MODELS, digest, read, write


def release_phase(output,model,priority,tasks):
    depth=MODELS[model][2]
    root=output/"primary"/model/f"k{depth}"
    phase=f"p{priority}-{model}"
    destination=output/"releases"/phase
    manifest=destination/"RELEASE.json"
    if manifest.is_file():
        return
    destination.mkdir(parents=True,exist_ok=True)
    data=[]
    for task in tasks:
        report=read(root/task/"COMPLETE.json")
        summary=report["arms"]
        native=summary["Native"]
        label=MODELS[model][0]
        current=summary[label]
        expected=BENCHMARKS["mmlu" if task=="mmlu_content" else task][2]
        paired=report["paired"]
        if native["n"]!=expected or current["n"]!=expected or paired["n"]!=expected:
            raise ValueError(f"Incomplete official panel in the stage release: {task}")
        data.append({"model":model,"task":task,"n":expected,"native":native["accuracy"],
                     "zerolabel":current["accuracy"],"delta_pp":paired["delta_pp"],
                     "ci_low_pp":paired["ci95_pp"][0],"ci_high_pp":paired["ci95_pp"][1],
                     "rescued":paired["rescued"],"damaged":paired["damaged"],
                     "mcnemar_exact":paired["p_exact_mcnemar"],"weight_sha256":report["binding"]["controller_sha256"]})
        archive=destination/f"{task}.tar.gz"
        scratch=archive.with_suffix(".partial")
        with tarfile.open(scratch,"w:gz",compresslevel=3) as stream:
            for file in sorted((root/task).rglob("*.json")):
                if file.parent.name=="groups":
                    continue
                stream.add(file,arcname=file.relative_to(root),recursive=False)
        scratch.replace(archive)
    if len({r["weight_sha256"] for r in data})!=1:
        raise ValueError("More than one controller was used in the stage release")
    with (destination/"PAIRED_RESULTS.csv").open("w",encoding="utf-8",newline="") as stream:
        table=csv.DictWriter(stream,fieldnames=list(data[0]))
        table.writeheader()
        table.writerows(data)
    lines=[f"# {model} · P{priority} 全量阶段报告","",
           f"本阶段使用同一控制器和固定深度 {depth}。每题配对保存，区间为 95% bootstrap。","",
           "| 任务 | 题数 | Native | ZeroLabel | 变化 pp | 95% CI pp |",
           "|---|---:|---:|---:|---:|---:|"]
    for row in data:
        lines.append(f"| {row['task']} | {row['n']:,} | {row['native']:.2%} | {row['zerolabel']:.2%} | "
                     f"{row['delta_pp']:+.2f} | [{row['ci_low_pp']:+.2f}, {row['ci_high_pp']:+.2f}] |")
    (destination/"REPORT_ZH.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    files={p.name:digest(p) for p in sorted(destination.iterdir()) if p.is_file()}
    write(manifest,{"phase":phase,"artifacts":list(files),"sha256":files})
