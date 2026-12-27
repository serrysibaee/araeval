"""Uncertainty of a finished run: paired bootstrap intervals for scores, ranks and model differences.

The items of every dataset are resampled with replacement and all scores are recomputed on each resample. All models
are scored on the same resample (paired), and items that share a passage or source question (`cluster` in the
per-item records) are resampled together. The overall score is the mean over the tasks every model completed.

Per-item scores follow the report: multiple choice uses the better of letter and cloze for that model and task,
values are averaged over the repeats, and items listed in a task's `exclude_items` are left out. chrF is resampled
from per-sentence statistics, so resampled values are corpus-level chrF as well.

Files written next to the report:
  intervals.csv           model, score, 95% interval, rank, 95% interval of the rank
  intervals_by_task.csv   the same per model and task (no ranks)
  pairwise.csv            difference of every model pair, its 95% interval, significant = interval excludes zero

The intervals cover the choice of items only, not prompt wording, sampling or hardware.
"""
from __future__ import annotations

import json
import re
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

CHRF_ORDER = 8                                        # chrF++: 6 character + 2 word n-gram orders
_REPEAT = re.compile(r"\.r\d+$")


def chrf_statistics(outputs: list[str], golds: list) -> np.ndarray:
    """Sentences x 24 matrix of chrF++ n-gram counts (hypothesis, reference, match per order)."""
    from sacrebleu.metrics import CHRF
    refs = [str(g[0]) if isinstance(g, (list, tuple)) else str(g) for g in golds]
    return np.asarray(CHRF(word_order=2)._extract_corpus_statistics(outputs, [refs]), dtype=np.float64)


def chrf_from_statistics(st: np.ndarray) -> np.ndarray:
    """Corpus chrF++ (beta = 2, as sacrebleu) from summed counts; the last axis holds the 24 counts."""
    hyp, ref, match = st[..., 0::3], st[..., 1::3], st[..., 2::3]
    ok = (hyp > 0) & (ref > 0)
    n = np.maximum(ok.sum(-1), 1)
    p = (np.divide(match, hyp, out=np.zeros_like(match), where=ok)).sum(-1) / n
    r = (np.divide(match, ref, out=np.zeros_like(match), where=ok)).sum(-1) / n
    d = 4 * p + r
    return 100 * np.divide(5 * p * r, d, out=np.zeros_like(d), where=d > 0)


def _mean_over_repeats(reps: list[dict], ids: list[str], key: str) -> np.ndarray:
    cols = []
    for recs in reps:
        cols.append([np.nan if recs[i].get(key) is None else float(recs[i][key]) for i in ids])
    return np.nanmean(np.asarray(cols, dtype=np.float64), axis=0) if cols else np.array([])


def _read_model(args):
    """One model folder -> (model name, {task: per-item scores or chrF counts})."""
    folder, exclude = Path(args[0]), args[1]
    files, name = defaultdict(list), folder.name
    for p in sorted(folder.glob("*.metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if m["status"] == "ok":
            name = m["model"]
            files[m["task"]].append((m.get("repeat", 0), m["primary_metric"], p))
    out = {}
    for task, reps in files.items():
        drop, metric, records = exclude.get(task, set()), reps[0][1], []
        keep = ("cluster", metric, "acc_letter", "acc_norm_cloze") + (("output", "gold") if metric == "chrf" else ())
        for _, _, p in sorted(reps, key=lambda x: x[0]):
            s = p.with_name(p.name[: -len(".metrics.json")] + ".samples.jsonl")
            if s.exists():
                with s.open(encoding="utf-8") as f:
                    recs = (json.loads(line) for line in f if line.strip())     # keep only what is scored (memory)
                    records.append({r["id"]: {k: r[k] for k in keep if k in r} for r in recs if r["id"] not in drop})
        if not records or not records[0]:
            continue
        ids = [i for i in records[0] if all(i in r for r in records)]
        first = records[0]
        item = {"ids": ids, "clusters": [str(first[i].get("cluster") or "") for i in ids]}
        if metric == "chrf":
            item["chrf"] = np.stack([chrf_statistics([r[i]["output"] for i in ids], [r[i]["gold"] for i in ids])
                                     for r in records])
        elif metric == "acc" and "acc_letter" in first[ids[0]]:
            letter, cloze = (_mean_over_repeats(records, ids, k) for k in ("acc_letter", "acc_norm_cloze"))
            item["x"] = 100 * (letter if np.nanmean(letter) >= np.nanmean(cloze) else cloze)
        elif metric in first[ids[0]]:
            item["x"] = 100 * _mean_over_repeats(records, ids, metric)
        else:
            continue                                  # corpus metric without per-item statistics
        out[task] = item
    return name, out


def read_items(run_dir: Path, exclude: dict[str, set] | None = None, workers: int = 2) -> dict[str, dict]:
    """{model: {task: per-item scores}} for every model with at least one finished task."""
    folders = sorted(p for p in (Path(run_dir) / "raw").iterdir() if p.is_dir())
    jobs = [(str(p), exclude or {}) for p in folders]
    if len(jobs) < 4 or workers < 2:
        res = [_read_model(j) for j in jobs]
    else:
        with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
            res = list(ex.map(_read_model, jobs))
    return {name: tasks for name, tasks in res if tasks}


def resampling_weights(clusters: list[str], n_boot: int, rng) -> np.ndarray:
    """Items x resamples matrix: how often each item is drawn. Items of one cluster are drawn together."""
    keys = [c or f"\0{i}" for i, c in enumerate(clusters)]
    code = np.unique(keys, return_inverse=True)[1]
    k = int(code.max()) + 1
    w = np.empty((len(keys), n_boot), dtype=np.float32)
    for b in range(n_boot):
        w[:, b] = np.bincount(rng.integers(0, k, k), minlength=k)[code]
    return w


def _task_scores(items: list[dict], pos: list[np.ndarray], w: np.ndarray) -> np.ndarray:
    """Models x resamples matrix of the scores of one task (0-100) for the item counts in w."""
    if "chrf" in items[0]:
        return np.stack([np.mean([chrf_from_statistics((s[p].T @ w).T) for s in it["chrf"]], axis=0)
                         for it, p in zip(items, pos)])
    x = np.stack([it["x"][p] for it, p in zip(items, pos)]).astype(w.dtype)
    ok = ~np.isnan(x)
    if ok.all():
        return (x @ w) / w.sum(axis=0)
    return (np.where(ok, x, 0) @ w) / np.maximum(ok.astype(w.dtype) @ w, 1e-9)


def bootstrap(items: dict[str, dict], tasks: list[str] | None = None, n_boot: int = 1000, seed: int = 0):
    """(models, tasks, point scores [task -> models], resampled scores [task -> models x n_boot])."""
    models = sorted(items)
    common = sorted(set.intersection(*(set(items[m]) for m in models)))
    tasks = [t for t in (tasks or common) if t in common]
    if not tasks:
        raise ValueError("no task was completed by every model")
    point, draws = {}, {}
    for t in tasks:
        shared = set.intersection(*(set(items[m][t]["ids"]) for m in models))
        ref = items[models[0]][t]
        ids = [i for i in ref["ids"] if i in shared]
        cluster = dict(zip(ref["ids"], ref["clusters"]))
        w = resampling_weights([cluster[i] for i in ids], n_boot,
                               np.random.default_rng([seed, zlib.crc32(t.encode())]))
        pos = []
        for m in models:
            where = {i: k for k, i in enumerate(items[m][t]["ids"])}
            pos.append(np.array([where[i] for i in ids]))
        its = [items[m][t] for m in models]
        point[t] = _task_scores(its, pos, np.ones((len(ids), 1)))[:, 0]
        draws[t] = _task_scores(its, pos, w)
    return models, tasks, point, draws


def write_intervals(run_dir: Path, exclude: dict[str, set] | None = None, n_boot: int = 1000, seed: int = 0,
                    workers: int = 2, tasks: list[str] | None = None) -> pd.DataFrame | None:
    """Compute the intervals of a run and write the three CSV files; returns the table of overall scores."""
    run_dir = Path(run_dir)
    items = read_items(run_dir, exclude, workers)
    if not items:
        return None
    try:
        models, tasks, point, draws = bootstrap(items, tasks, n_boot, seed)
    except ValueError as e:
        print(f"note: no intervals written ({e})")
        return None
    pct = lambda a: np.percentile(a, [2.5, 97.5], axis=-1)
    score, boot = np.mean([point[t] for t in tasks], axis=0), np.mean([draws[t] for t in tasks], axis=0)
    ranks = (-boot).argsort(axis=0, kind="stable").argsort(axis=0, kind="stable") + 1
    (lo, hi), (rlo, rhi) = pct(boot), pct(ranks)
    table = pd.DataFrame({"model": models, "score": score, "ci_lo": lo, "ci_hi": hi,
                          "rank": pd.Series(score).rank(ascending=False, method="min").astype(int),
                          "rank_lo": np.floor(rlo).astype(int), "rank_hi": np.ceil(rhi).astype(int),
                          "n_tasks": len(tasks)}).sort_values("rank")
    table.round(3).to_csv(run_dir / "intervals.csv", index=False, encoding="utf-8-sig")
    rows = []
    for t in tasks:
        a, b = pct(draws[t])
        rows += [{"model": m, "task": t, "score": s, "ci_lo": x, "ci_hi": y}
                 for m, s, x, y in zip(models, point[t], a, b)]
    pd.DataFrame(rows).round(3).to_csv(run_dir / "intervals_by_task.csv", index=False, encoding="utf-8-sig")
    order, pairs = [int(i) for i in np.argsort(-score, kind="stable")], []
    for x, i in enumerate(order):
        for j in order[x + 1:]:
            a, b = pct(boot[i] - boot[j])
            pairs.append({"model_a": models[i], "model_b": models[j], "difference": score[i] - score[j],
                          "ci_lo": a, "ci_hi": b, "significant": bool(a > 0 or b < 0)})
    pd.DataFrame(pairs).round(3).to_csv(run_dir / "pairwise.csv", index=False, encoding="utf-8-sig")
    return table
