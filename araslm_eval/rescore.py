"""Apply the current scoring rules to the outputs stored in a run, without running any model.

Versions before 0.4.0 did not stop instruct models at the next example label of a few-shot prompt (GSM8K), so a model
that went on to invent another example had the invented answer scored. `rescore` cuts the stored outputs at that label
and recomputes the metrics. Decoding is greedy, so this equals stopping during generation.

The original text is kept as `output_full` in the per-item record and the original metrics as `metrics_before_rescore`.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from .backends.base import truncate_at_stop
from .metrics import SAMPLE_METRICS, corpus_scores, mean_stderr, rouge
from .schema import TaskSpec
from .tasks.generate import GenerateTask


def _replace(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def rescore_file(mpath: Path) -> tuple[float, float] | None:
    """Rescore one (model, task, repeat); returns (old, new) primary score, or None if nothing applies."""
    m = json.loads(mpath.read_text(encoding="utf-8"))
    if m["status"] != "ok" or m["task_type"] != "generate" or m["model_type"] != "instruct" or not m.get("num_fewshot"):
        return None
    spath = mpath.with_name(mpath.name[: -len(".metrics.json")] + ".samples.jsonl")
    known = {f.name for f in dataclasses.fields(TaskSpec)}
    spec = TaskSpec(**{k: v for k, v in m["settings"]["task"].items() if k in known})
    stops = GenerateTask(spec, {}).base_stop()
    names, records, changed = spec.metrics or ["em"], [], False
    for line in spath.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        cut = truncate_at_stop(r["output"], stops).strip()
        if cut != r["output"]:
            changed = True
            r.setdefault("output_full", r["output"])
            r["output"] = cut
            r.update({n: SAMPLE_METRICS[n](cut, r["gold"]) for n in names if n in SAMPLE_METRICS})
            if "rouge" in names:
                r.update(rouge(cut, r["gold"]))
        records.append(r)
    if not changed:
        return None
    new = dict(m["metrics"])
    for k in [n for n in names if n in SAMPLE_METRICS] + (["rouge1", "rouge2", "rougeL"] if "rouge" in names else []):
        new[k], new[k + "_stderr"] = mean_stderr([r[k] for r in records])
    new.update(corpus_scores([r["output"] for r in records], [r["gold"] for r in records], names))
    m.setdefault("metrics_before_rescore", m["metrics"])
    old, m["metrics"] = m["metrics"], new
    _replace(spath, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    _replace(mpath, json.dumps(m, ensure_ascii=False, indent=1))
    return old[m["primary_metric"]], new[m["primary_metric"]]


def rescore_run(run_dir: Path, log=print) -> int:
    n = 0
    for p in sorted((Path(run_dir) / "raw").rglob("*.metrics.json")):
        res = rescore_file(p)
        if res:
            n += 1
            log(f"{p.parent.name} / {p.name[: -len('.metrics.json')]}: {res[0]:.4f} -> {res[1]:.4f}")
    log(f"{n} result files rescored")
    return n
