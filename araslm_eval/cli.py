"""Command line: python -m araslm_eval <command>

  run       evaluate models × tasks and write the report
  report    rebuild the report and the bootstrap intervals from an existing run directory
  rescore   apply the current scoring rules to the stored outputs of a run (no model needed)
  list      show the task registry (name, type, category, enabled)
  check     load every selected task and print one rendered prompt (no model needed)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_models, load_run_config, load_tasks, select_models, select_tasks
from .report import build_report
from .runner import Runner, slug

HERE = Path(__file__).resolve().parent.parent


def _common(p):
    p.add_argument("--config", help="run config YAML (see configs/run_example.yaml)")
    p.add_argument("--tasks", default=str(HERE / "configs" / "tasks.yaml"), help="task registry YAML")
    p.add_argument("--select", help="comma list of task names / tags / categories, or 'all'")
    p.add_argument("--limit", type=int, help="max items per task (quick runs)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="araslm-eval")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    _common(r)
    r.add_argument("--models", help="models file: .yaml / .csv / .txt (one HF id per line)")
    r.add_argument("--out", help="output directory (default results/)")
    r.add_argument("--name", help="run name")
    r.add_argument("--mcq-mode", choices=["loglik", "generate", "auto"])
    r.add_argument("--mcq-max-new-tokens", type=int, help="length limit of generated MCQ answers (default from config)")
    r.add_argument("--mcq-style", choices=["task", "both"], help="both: score letter and cloze, keep the better (OLMES)")
    r.add_argument("--allow-judge", action="store_true", help="enable paid LLM-judge tasks")
    r.add_argument("--force", action="store_true", help="re-run even if cached results exist")
    r.add_argument("--backend", help="override backend for every model (vllm/hf/openai/dummy)")
    r.add_argument("--model-select", help="comma list: model names, sets (core/extended/control), family, tier, type")
    r.add_argument("--model-exclude", help="comma list removed after selection, e.g. edge_total_gt4b")
    r.add_argument("--repeats", type=int, help="run every (model, task) n times and average (default from config)")
    r.add_argument("--shard", help="i/n: run every n-th model starting at i (0-based), e.g. 0/3, 1/3, 2/3 on three "
                                   "GPUs with the same run name")

    ms = sub.add_parser("models", help="show which models a config/selection resolves to")
    ms.add_argument("--config")
    ms.add_argument("--models")
    ms.add_argument("--model-select")
    ms.add_argument("--model-exclude")
    ms.add_argument("--shard")

    rep = sub.add_parser("report")
    rep.add_argument("run_dir")
    rep.add_argument("--no-intervals", action="store_true", help="skip the bootstrap (faster)")
    rep.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples (default 1000)")

    rs = sub.add_parser("rescore")
    rs.add_argument("run_dir")

    ls = sub.add_parser("list")
    ls.add_argument("--tasks", default=str(HERE / "configs" / "tasks.yaml"))

    ck = sub.add_parser("check")
    _common(ck)

    a = ap.parse_args(argv)

    if a.cmd == "report":
        build_report(Path(a.run_dir), intervals=not a.no_intervals, n_boot=a.n_boot)
        return

    if a.cmd == "rescore":
        from .rescore import rescore_run
        rescore_run(Path(a.run_dir))
        return

    if a.cmd == "models":
        cfg = load_run_config(a.config)
        models = _resolve_models(cfg, a)
        for m in models:
            meta = m.meta
            print(f"{m.name:44s} {m.type:8s} {str(meta.get('set', '')):9s} {str(meta.get('tier', '')):14s} "
                  f"{str(meta.get('total_params_b', '')):>6s}  {meta.get('arabic_category', '')}")
        print(f"\n{len(models)} models selected")
        return

    tasks_all = load_tasks(a.tasks)
    if a.cmd == "list":
        for t in tasks_all:
            flag = "on " if t.enabled else "off"
            print(f"{flag} {t.name:34s} {t.type:9s} {t.category:36s} {','.join(t.tags):22s} {t.disabled_reason or t.needs_check}")
        print(f"\n{sum(t.enabled for t in tasks_all)} enabled / {len(tasks_all)} tasks")
        return

    cfg = load_run_config(a.config)
    for key, val in (("select", a.select), ("limit", a.limit)):
        if val is not None:
            cfg[key] = val
    tasks = select_tasks(tasks_all, cfg["select"])

    if a.cmd == "check":
        from .backends.dummy import DummyBackend
        from .data import load_task
        from .schema import ModelSpec
        from .tasks import TASK_TYPES
        dummy = DummyBackend(ModelSpec(name="check", path="-", type="base"))
        for t in tasks:
            if not t.enabled:
                print(f"--- {t.name}: disabled ({t.disabled_reason})")
                continue
            try:
                samples, shots = load_task(t, limit=cfg.get("limit") or 50)
                task = TASK_TYPES[t.type](t, cfg, is_base=True)   # base-model prompt (shows base few-shot)
                s = samples[0]
                picked = task.pick_shots(shots, s)
                if hasattr(task, "formulations"):      # MCQ: one prompt per scored formulation
                    prompt = "\n".join(f"[{f}]\n{task.build_prompt(s, picked, form=f)[:700]}" for f in task.formulations())
                else:
                    prompt = (task.build_prompt(s, picked) if hasattr(task, "build_prompt") else s.question)[:700]
                print(f"=== {t.name} ({len(samples)} items loaded, gold={s.gold!r:.60})\n{prompt}\n")
            except Exception as e:
                print(f"!!! {t.name}: {type(e).__name__}: {e}\n")
        return

    # run
    if a.models:
        cfg["models"] = a.models
    if not cfg.get("models"):
        sys.exit("no models: pass --models or set `models:` in the run config")
    for key, val in (("output_dir", a.out), ("run_name", a.name), ("mcq_mode", a.mcq_mode), ("mcq_style", a.mcq_style),
                     ("mcq_max_new_tokens", a.mcq_max_new_tokens)):
        if val:
            cfg[key] = val
    if a.allow_judge:
        cfg["allow_judge"] = True
    if a.repeats:
        cfg["repeats"] = a.repeats
    models = _resolve_models(cfg, a)
    if a.backend:
        for m in models:
            m.backend = a.backend
    print(f"{len(models)} models × {len(tasks)} tasks -> {Path(cfg['output_dir']) / slug(cfg['run_name'])}")
    out = Runner(models, tasks, cfg).run(force=a.force)
    build_report(out, run_cfg=cfg)


def _resolve_models(cfg, a):
    if getattr(a, "models", None):
        cfg["models"] = a.models
    if not cfg.get("models"):
        sys.exit("no models: pass --models or set `models:` in the run config")
    for key, val in (("model_select", a.model_select), ("model_exclude", a.model_exclude)):
        if val:
            cfg[key] = val
    models = select_models(load_models(cfg["models"]), cfg.get("model_select"), cfg.get("model_exclude"))
    if getattr(a, "shard", None):
        i, n = (int(x) for x in a.shard.split("/"))
        if not 0 <= i < n:
            sys.exit("--shard i/n needs 0 <= i < n")
        models = models[i::n]
    if not models:
        sys.exit("model selection matched no models")
    return models


if __name__ == "__main__":
    main()
