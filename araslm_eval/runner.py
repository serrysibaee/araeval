"""Runs every selected task for every model; finished (model, task) pairs are cached and unfinished ones resume mid-task.

With `repeats: n` every (model, task) whose prompts can change between repeats is run n times: repeat r uses other
few-shot examples and (MCQ) options rotated by r positions. The report averages the repeats.

A cached result is reused only when the settings that produced it (task spec, model spec, run options such as
limit / mcq_style) are unchanged; otherwise the pair is re-run. Skipped pairs are re-checked on every run."""
from __future__ import annotations

import dataclasses
import gc
import json
import re
import time
import traceback
from pathlib import Path

from .backends import load_backend, resolve_kind
from .checkpoint import CheckpointedBackend
from .data import load_task, stable_hash
from .env import hub_sha, software
from .judges.common import JudgeCache, make_judge
from .schema import ModelSpec, TaskSpec
from .tasks import TASK_TYPES
from .tasks.mcq import GENERATE_FORMAT

# fields that do not change model answers; exclude_items is applied when scores are aggregated (report, stats)
TASK_DESCRIPTIVE = {"category", "tags", "source_name", "needs_check", "enabled", "disabled_reason", "exclude_items"}
MODEL_RESULT_KEYS = ("path", "type", "backend", "dtype", "max_model_len", "revision", "load_in_4bit",
                     "system_prompt", "chat_template_kwargs")
MCQ_RUN_KEYS = ("letters", "mcq_mode", "mcq_style", "mcq_max_new_tokens")
# Bumped when the way chat prompts are built changes, so cached instruct results are re-run (base results stay).
# 2 (Dec 2026): no extra BOS before chat-templated prompts; prompt_suffix.
CHAT_FORMAT = 2


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def _changed(old: dict | None, new: dict) -> str:
    """'run.limit: 20 -> None, ...' for the settings that differ."""
    if not old:
        return "cached before settings were recorded"
    diffs = []
    for sec in sorted(set(old) | set(new)):
        o, n = old.get(sec) or {}, new.get(sec) or {}
        diffs += [f"{sec}.{k}: {o.get(k)!r} -> {n.get(k)!r}" for k in sorted(set(o) | set(n)) if o.get(k) != n.get(k)]
    return ", ".join(diffs)


class Runner:
    def __init__(self, models: list[ModelSpec], tasks: list[TaskSpec], cfg: dict, log=print):
        self.models, self.tasks, self.cfg, self.log = models, tasks, cfg, log
        self.out = Path(cfg["output_dir"]) / slug(cfg["run_name"])
        (self.out / "raw").mkdir(parents=True, exist_ok=True)
        self._data_cache: dict[str, tuple] = {}
        self._hub_sha: dict[str, str | None] = {}      # commit hash per model / dataset repo
        self.judge = self.judge_cache = None
        if cfg.get("allow_judge") and any(t.type == "judge" and t.enabled for t in tasks):
            self.judge = make_judge(cfg["judge"])
            self.judge_cache = JudgeCache(self.out / "judge_cache.jsonl")

    # ------------------------------------------------------------------
    def _skip_reason(self, m: ModelSpec, t: TaskSpec) -> str | None:
        if not t.enabled:
            return f"disabled: {t.disabled_reason}"
        if t.requires == "instruct" and not m.is_instruct:
            return "requires an instruct model"
        if t.type == "judge" and not self.cfg.get("allow_judge"):
            return "judge tasks off (set allow_judge: true)"
        return None

    def _paths(self, m: ModelSpec, t: TaskSpec, r: int = 0):
        """metrics / samples / partial files; repeat r > 0 adds `.r<r>` to the names."""
        d = self.out / "raw" / slug(m.name)
        stem = slug(t.name) + (f".r{r}" if r else "")
        return d / f"{stem}.metrics.json", d / f"{stem}.samples.jsonl", d / f"{stem}.partial.jsonl"

    def _data(self, t: TaskSpec):
        if t.name not in self._data_cache:
            self._data_cache[t.name] = load_task(t, limit=self.cfg.get("limit"), seed=self.cfg.get("seed", 1234))
        return self._data_cache[t.name]

    def _task(self, m: ModelSpec, t: TaskSpec, r: int = 0):
        task = TASK_TYPES[t.type](t, self.cfg, is_base=not m.is_instruct, repeat=r)
        if t.type == "judge":
            task.judge, task.cache = self.judge, self.judge_cache
        return task

    def _repeats(self, m: ModelSpec, t: TaskSpec) -> int:
        """How many times to run (model, task): `repeats` if a repeat can change the result, else once.
        Decoding is greedy, so a prompt that is the same in every repeat gives the same answer."""
        n = max(1, int(self.cfg.get("repeats") or 1))
        if n == 1:
            return 1
        task = self._task(m, t)
        if t.type == "mcq":
            loglik_ok = resolve_kind(m) != "openai"
            return n if task.varies_with_repeat(task.mode_for(m, loglik_ok)) else 1
        return n if task.varies_with_repeat() else 1

    def _settings(self, m: ModelSpec, t: TaskSpec, r: int = 0) -> dict:
        """Everything that can change a (model, task) result; a cached result is reused only if these match."""
        task = {k: v for k, v in dataclasses.asdict(t).items() if k not in TASK_DESCRIPTIVE}
        task["fields"] = {k: v for k, v in t.fields.items() if k != "cluster"}
        run = {"limit": self.cfg.get("limit")}
        if run["limit"] or t.limit:
            run["seed"] = self.cfg.get("seed")
        if t.type == "mcq":
            run.update({k: self.cfg.get(k) for k in MCQ_RUN_KEYS})
            if self._task(m, t).mode_for(m, resolve_kind(m) != "openai") == "generate":
                run["generate_format"] = GENERATE_FORMAT
        if t.type == "judge":
            run["judge"] = {k: v for k, v in (self.cfg.get("judge") or {}).items() if k != "concurrency"}
        if r:
            run["repeat"] = r
        model = {k: getattr(m, k) for k in MODEL_RESULT_KEYS}
        if m.is_instruct:
            model["chat_format"] = CHAT_FORMAT
            if m.prompt_suffix:
                model["prompt_suffix"] = m.prompt_suffix
        settings = {"task": task, "model": model, "run": run}
        return json.loads(json.dumps(settings, ensure_ascii=False, sort_keys=True, default=str))

    def _env(self, backend, m: ModelSpec, t: TaskSpec) -> dict:
        online = m.backend != "dummy"
        if t.hf_id not in self._hub_sha:
            self._hub_sha[t.hf_id] = hub_sha(t.hf_id, "dataset") if online else None
        if m.path not in self._hub_sha:
            self._hub_sha[m.path] = hub_sha(m.path, "model", m.revision) if online else None
        return {**software(), **backend.describe(), "model_sha": self._hub_sha[m.path],
                "dataset_sha": self._hub_sha[t.hf_id]}

    def _write(self, m, t, status, metrics=None, records=None, error=None, seconds=0.0, n=0, settings=None, env=None,
               r: int = 0):
        mpath, spath, _ = self._paths(m, t, r)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        task = self._task(m, t, r)
        settings = settings or self._settings(m, t, r)
        base_only = (not m.is_instruct and t.base_fewshot is not None and t.base_fewshot != (t.num_fewshot or 0))
        payload = {"model": m.name, "model_path": m.path, "model_type": m.type, "model_meta": m.meta,
                   "task": t.name, "task_type": t.type, "category": t.category, "hf_id": t.hf_id,
                   "primary_metric": task.primary_metric, "status": status, "n": n, "repeat": r,
                   "num_fewshot": task.n_shots, "fewshot_base_only": bool(base_only and task.n_shots),
                   "metrics": metrics or {}, "error": error, "seconds": round(seconds, 1),
                   "needs_check": t.needs_check, "limit": self.cfg.get("limit"),
                   "fingerprint": stable_hash(json.dumps(settings, sort_keys=True)), "settings": settings,
                   "env": env}
        mpath.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        if records is not None:
            with spath.open("w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False, default=lambda o: sorted(o) if isinstance(o, set) else str(o)) + "\n")

    def _drop_repeats_from(self, m, t, first: int):
        """Remove files of repeats >= first (left over from a run with more repeats)."""
        d = self.out / "raw" / slug(m.name)
        for p in d.glob(f"{slug(t.name)}.r*.*") if d.exists() else []:
            mt = re.fullmatch(re.escape(slug(t.name)) + r"\.r(\d+)\.(metrics\.json|samples\.jsonl|partial\.jsonl)", p.name)
            if mt and int(mt.group(1)) >= first:
                p.unlink(missing_ok=True)

    def _load(self, m: ModelSpec):
        """Load the model; if vLLM cannot load it, try the HF backend (slower, but supports more architectures
        and does not need ~90% of the GPU free)."""
        self.log(f"loading model {m.name} ({m.path}) ...")
        try:
            return load_backend(m)
        except Exception as e:
            if resolve_kind(m) != "vllm" or not self.cfg.get("hf_fallback", True):
                raise
            self.log(f"vLLM could not load {m.name} ({type(e).__name__}: {str(e)[:300]}); retrying with the HF backend")
            _free_gpu()
            return load_backend(dataclasses.replace(m, backend="hf"))

    # ------------------------------------------------------------------
    def run(self, force: bool = False):
        # vLLM needs most of the GPU free when it starts, so models on the HF backend go last
        models = sorted(self.models, key=lambda m: m.backend == "hf")
        total = len(models) * len(self.tasks)
        k = 0
        for m in models:
            backend = load_err = None
            for t in self.tasks:
                k += 1
                reason = self._skip_reason(m, t)
                n_rep = 1 if reason else self._repeats(m, t)
                self._drop_repeats_from(m, t, n_rep)
                all_ok = True
                for r in range(n_rep):
                    tag = f"[{k}/{total}] {m.name} × {t.name}" + (f" (repeat {r + 1}/{n_rep})" if n_rep > 1 else "")
                    mpath, _, ppath = self._paths(m, t, r)
                    settings = self._settings(m, t, r)
                    if mpath.exists() and not force:
                        prev = json.loads(mpath.read_text(encoding="utf-8"))
                        if prev["status"] == "ok":
                            if prev.get("fingerprint") == stable_hash(json.dumps(settings, sort_keys=True)):
                                self.log(f"{tag}: cached")
                                continue
                            self.log(f"{tag}: settings changed ({_changed(prev.get('settings'), settings)}) - re-running")
                    if reason:
                        self._write(m, t, "skipped", error=reason, settings=settings)
                        self.log(f"{tag}: skipped - {reason}")
                        continue
                    if force:
                        ppath.unlink(missing_ok=True)
                    t0 = time.time()
                    try:
                        samples, shots = self._data(t)
                        if not samples:
                            raise RuntimeError("no usable samples after mapping/filters")
                        if backend is None:
                            if load_err:  # don't reload a model that already failed for this run
                                raise RuntimeError(f"model failed to load: {load_err}")
                            try:
                                backend = self._load(m)
                            except Exception as e:
                                load_err = f"{type(e).__name__}: {e}"
                                raise
                        task = self._task(m, t, r)
                        reuse = [self._paths(m, t, 0)[2]] if r else []   # answers that are the same in every repeat
                        records, metrics = task.run(CheckpointedBackend(backend, ppath, tag, reuse=reuse), samples, shots)
                        clusters = {s.id: s.cluster for s in samples if s.cluster}
                        for rec in records if clusters else []:
                            if rec.get("id") in clusters:
                                rec["cluster"] = clusters[rec["id"]]
                        self._write(m, t, "ok", metrics, records, seconds=time.time() - t0, n=len(samples),
                                    settings=settings, env=self._env(backend, m, t), r=r)
                        if n_rep == 1 or r:      # repeat 0's answers stay until the other repeats have used them
                            ppath.unlink(missing_ok=True)
                        pm = task.primary_metric
                        self.log(f"{tag}: {pm}={metrics.get(pm, float('nan')):.4f} (n={len(samples)}, {time.time()-t0:.0f}s)")
                    except Exception as e:
                        all_ok = False
                        self._write(m, t, "error", error=f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}",
                                    seconds=time.time() - t0, settings=settings, r=r)
                        self.log(f"{tag}: ERROR {type(e).__name__}: {e}")
                if n_rep > 1 and all_ok:
                    self._paths(m, t, 0)[2].unlink(missing_ok=True)
            if backend is not None:
                backend.close()
                backend = None
                _free_gpu()
        return self.out


def _free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
