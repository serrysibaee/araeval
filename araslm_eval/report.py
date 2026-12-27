"""Aggregate raw per-(model, task) results into CSV/JSON/Excel reports and a terminal summary.

Repeats (`raw/<model>/<task>.r<k>.metrics.json`) are averaged: every metric is the mean over the repeats that
finished, `repeat_std` is the spread between them. For MCQ tasks scored both ways (letter + cloze) the better
formulation is chosen after averaging (OLMES).

Outputs (in the run directory):
  leaderboard.xlsx   models × (six categories -> their datasets), few-shot cells coloured, legend below
  leaderboard.csv    the same table; two header rows (category, dataset)
  results_long.csv   one row per model × task × metric (value, stderr, repeat_std, n_repeats, shots, ...)
  by_group.csv       per-group breakdown (subject / dialect / config) of the primary metric
  intervals*.csv     95% bootstrap intervals of scores and ranks; pairwise.csv: differences between models (stats.py)
  task_status.csv    status of every model × task (ok / skipped / error + reason)
  report.json        everything above in one machine-readable file, plus run metadata
"""
from __future__ import annotations

import csv
import io
import json
import math
import platform
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import __version__

SCALE_100 = {"chrf", "bleu"}          # corpus metrics already on 0-100
ENV_KEYS = ("gpu", "cuda", "torch", "transformers", "vllm", "backend")
CATEGORY_ORDER = ["Knowledge", "Culture & dialects", "Linguistic competence", "Reasoning",
                  "Instruction & generation", "Trust & safety"]
CATEGORY_FILL = {"Knowledge": "DDEBF7", "Culture & dialects": "E2EFDA", "Linguistic competence": "FFF2CC",
                 "Reasoning": "E4DFEC", "Instruction & generation": "FCE4EC", "Trust & safety": "EDEDED"}
OTHER_FILL = "F2F2F2"
FEWSHOT_FILL = "F8CBAD"                # cells scored with few-shot examples that the other model type did not get
INFO_COLS = [("model", "Model"), ("model_type", "Type"), ("tier", "Tier"), ("arabic_category", "Arabic")]
OVERALL_COLS = [("overall", "Overall"), ("overall_common", "Overall (common tasks)"), ("tasks_done", "Tasks done")]


def _to100(metric: str, v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v) if metric in SCALE_100 else 100.0 * float(v)


REGISTRY = Path(__file__).resolve().parent.parent / "configs" / "tasks.yaml"


def _task_order() -> list[str]:
    """Registry order of tasks (configs/tasks.yaml), used to order datasets inside a category."""
    from .config import load_tasks
    return [t.name for t in load_tasks(REGISTRY)] if REGISTRY.exists() else []


def _records(m: dict, drop: set) -> list[dict]:
    if not m["_samples"].exists():
        return []
    with m["_samples"].open(encoding="utf-8") as f:
        return [r for r in (json.loads(line) for line in f if line.strip()) if r.get("id") not in drop]


def _without_excluded(m: dict, records: list[dict]) -> None:
    """Replace the metrics of one result by their means over the kept items (`exclude_items`)."""
    from .metrics import mean_stderr
    for k in [k for k in m["metrics"] if k + "_stderr" in m["metrics"]]:
        vals = [r[k] for r in records if isinstance(r.get(k), (int, float))]
        if vals:
            m["metrics"][k], m["metrics"][k + "_stderr"] = mean_stderr(vals)
    m["n"] = len(records)


def _aggregate(oks: list[dict]) -> tuple[dict, dict]:
    """Mean of every numeric metric over the finished repeats; (metrics, repeat_std)."""
    keys = sorted({k for m in oks for k, v in m["metrics"].items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    agg, spread = {}, {}
    for k in keys:
        vals = [m["metrics"][k] for m in oks if isinstance(m["metrics"].get(k), (int, float))]
        vals = [v for v in vals if not (isinstance(v, float) and math.isnan(v))]
        if not vals:
            continue
        agg[k] = sum(vals) / len(vals)
        if not k.endswith("_stderr"):
            spread[k] = statistics.stdev(vals) if len(vals) > 1 else None
    first = oks[0]["metrics"]
    for k, v in first.items():          # text fields (mode, formulation, ...) from the first repeat
        if isinstance(v, str):
            agg[k] = v
    if "acc_letter" in agg and "acc_norm_cloze" in agg:
        # OLMES on the averaged scores: keep the better formulation for this model and task
        best = "letter" if agg["acc_letter"] >= agg["acc_norm_cloze"] else "cloze"
        key = "acc_letter" if best == "letter" else "acc_norm_cloze"
        agg["acc"], agg["formulation"] = agg[key], best
        if key + "_stderr" in agg:
            agg["acc_stderr"] = agg[key + "_stderr"]
        spread["acc"] = spread.get(key)
    return agg, spread


def build_report(run_dir: Path, run_cfg: dict | None = None, print_summary: bool = True, intervals: bool = True,
                 n_boot: int = 1000, exclude: dict[str, set] | None = None) -> dict:
    """exclude: {task: item ids} left out of the scores (default: the registry's `exclude_items` files)."""
    run_dir = Path(run_dir)
    if exclude is None:
        from .config import load_exclusions
        exclude = load_exclusions(REGISTRY) if REGISTRY.exists() else {}
    files = sorted((run_dir / "raw").rglob("*.metrics.json"))
    if not files:
        raise SystemExit(f"no results under {run_dir/'raw'}")
    by_pair: dict[tuple, list] = defaultdict(list)
    for p in files:
        m = json.loads(p.read_text(encoding="utf-8"))
        m["_samples"] = p.with_name(p.name[: -len(".metrics.json")] + ".samples.jsonl")
        by_pair[(m["model"], m["task"])].append(m)

    long_rows, status_rows, group_rows = [], [], []
    shots_info = {}                     # (model, task) -> (shots, base-only few-shot?)
    envs = {}
    for (model, task), reps in by_pair.items():
        reps.sort(key=lambda m: m.get("repeat", 0))
        first = reps[0]
        oks = [m for m in reps if m["status"] == "ok"]
        meta = first.get("model_meta") or {}
        env = (oks[0] if oks else first).get("env") or {}
        bad = [m for m in reps if m["status"] == "error"]
        status_rows.append({"model": model, "task": task, "status": "ok" if oks else first["status"],
                            "n": first["n"], "repeats_ok": len(oks), "repeats_failed": len(bad),
                            "seconds": round(sum(m.get("seconds", 0) for m in reps), 1),
                            "reason": ((bad[0] if bad else first).get("error") or "").split("\n")[0],
                            "needs_check": first.get("needs_check", ""), "backend": env.get("backend", ""),
                            "dtype": env.get("dtype", ""), "gpu": env.get("gpu", "")})
        for m in reps:
            e = m.get("env") or {}
            if e:
                key = {k: e.get(k) for k in ENV_KEYS}
                envs[json.dumps(key, sort_keys=True)] = key
        if not oks:
            continue
        drop = exclude.get(task, set())
        for m in oks:
            m["_records"] = _records(m, drop)
            if drop and m["_records"]:
                _without_excluded(m, m["_records"])
        agg, spread = _aggregate(oks)
        pm = first["primary_metric"]
        shots_info[(model, task)] = (first.get("num_fewshot", 0), bool(first.get("fewshot_base_only")))
        for k, v in agg.items():
            if k.endswith("_stderr") or isinstance(v, str):
                continue
            long_rows.append({"model": model, "model_type": first["model_type"], "model_path": first["model_path"],
                              "tier": meta.get("slm_tier", meta.get("tier", "")),
                              "arabic_category": meta.get("arabic_category", ""),
                              "task": task, "category": first["category"], "task_type": first["task_type"],
                              "metric": k, "value": v, "stderr": agg.get(k + "_stderr"),
                              "repeat_std": spread.get(k), "n_repeats": len(oks),
                              "is_primary": k == pm, "n": first["n"],
                              "num_fewshot": first.get("num_fewshot", 0),
                              "fewshot_base_only": bool(first.get("fewshot_base_only")),
                              "mcq_mode": agg.get("mode", ""), "formulation": agg.get("formulation", ""),
                              "limit": first.get("limit")})
        # per-group breakdown from per-sample records, averaged over repeats
        gkey = {"letter": "acc_letter", "cloze": "acc_norm_cloze"}.get(agg.get("formulation"), pm) \
            if "acc_letter" in agg and pm == "acc" else pm
        per_group = defaultdict(list)
        for m in oks:
            vals = defaultdict(list)
            for r in m.pop("_records"):
                if r.get("group") and isinstance(r.get(gkey), (int, float)):
                    vals[r["group"]].append(r[gkey])
            for g, v in vals.items():
                per_group[g].append((sum(v) / len(v), len(v)))
        for g, lst in per_group.items():
            group_rows.append({"model": model, "task": task, "group": g, "metric": gkey,
                               "value": sum(v for v, _ in lst) / len(lst), "n": lst[0][1], "n_repeats": len(lst)})

    long_df = pd.DataFrame(long_rows)
    status_df = pd.DataFrame(status_rows)
    group_df = pd.DataFrame(group_rows)
    run_dir.joinpath("results_long.csv").write_text(long_df.to_csv(index=False), encoding="utf-8-sig")
    run_dir.joinpath("task_status.csv").write_text(status_df.to_csv(index=False), encoding="utf-8-sig")
    run_dir.joinpath("by_group.csv").write_text(group_df.to_csv(index=False), encoding="utf-8-sig")

    board, layout, common = _leaderboard(long_df)
    if board is not None:
        _write_csv(board, layout, run_dir / "leaderboard.csv")
        try:
            _write_xlsx(board, layout, shots_info, common, run_dir / "leaderboard.xlsx")
        except ImportError:
            print("note: install openpyxl for leaderboard.xlsx (pip install openpyxl)")

    report = {
        "araslm_eval_version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "environments": list(envs.values()),    # distinct software/hardware stacks the results came from
        "run_config": run_cfg,
        "scoring_note": "scores are the task's primary metric on 0-100, averaged over repeats. Category columns are "
                        "unweighted means over the category's tasks a model completed; 'overall' is the mean over all "
                        "its tasks, 'overall_common' the mean over the tasks every model on the board completed "
                        "(use it to compare base and instruct models).",
        "common_tasks": common,
        "leaderboard": _board_records(board, layout) if board is not None else [],
        "results": long_rows,
        "groups": group_rows,
        "status": status_rows,
    }
    ci = None
    if intervals:
        from .stats import write_intervals
        ci = write_intervals(run_dir, exclude, n_boot=n_boot)
        report["intervals"] = [] if ci is None else ci.round(3).to_dict("records")
    report["excluded_items"] = {t: len(v) for t, v in exclude.items() if any(k[1] == t for k in by_pair)}
    run_dir.joinpath("report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    if print_summary:
        _print_summary(board, layout, status_df, run_dir, common)
        if len(envs) > 1:
            print(f"\nnote: results come from {len(envs)} different software/hardware stacks (see report.json "
                  f"'environments'); small score differences between models may reflect that")
    return report


# ---------------------------------------------------------------------------------------------------- leaderboard
def _leaderboard(long_df: pd.DataFrame):
    """(board, layout, common tasks). board: one row per model with info, overall, category and task columns
    (flat names); layout: [(category, [tasks])] in display order."""
    if long_df.empty:
        return None, [], []
    prim = long_df[long_df.is_primary].copy()
    prim["score"] = [_to100(mt, v) for mt, v in zip(prim.metric, prim.value)]
    scores = prim.pivot_table(index="model", columns="task", values="score", aggfunc="first")
    cat_of = prim.groupby("task").category.first().to_dict()
    order = _task_order()
    rank = {t: i for i, t in enumerate(order)}
    cats = sorted(set(cat_of.values()), key=lambda c: (CATEGORY_ORDER.index(c) if c in CATEGORY_ORDER else 99, c))
    layout = [(c, sorted([t for t in scores.columns if cat_of[t] == c], key=lambda t: (rank.get(t, 999), t)))
              for c in cats]
    info = prim.groupby("model")[["model_type", "tier", "arabic_category"]].first()
    board = info.copy()
    board["overall"] = scores.mean(axis=1)
    common = [t for t in scores.columns if scores[t].notna().all()]
    board["overall_common"] = scores[common].mean(axis=1) if common else float("nan")
    board["tasks_done"] = scores.notna().sum(axis=1)
    for c, tasks in layout:
        board[f"[{c}]"] = scores[tasks].mean(axis=1)
        for t in tasks:
            board[t] = scores[t]
    board = board.sort_values(["overall_common", "overall"], ascending=False).round(2)
    board.index.name = "model"
    return board.reset_index(), layout, sorted(common, key=lambda t: (rank.get(t, 999), t))


def _columns(layout):
    """[(group header, sub header, board column)] in display order."""
    cols = [("Model", label, key) for key, label in INFO_COLS] + [("Overall", label, key) for key, label in OVERALL_COLS]
    for c, tasks in layout:
        cols.append((c, "Average", f"[{c}]"))
        cols += [(c, t, t) for t in tasks]
    return cols


def _write_csv(board, layout, path: Path):
    cols = _columns(layout)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow([g for g, _, _ in cols])
    w.writerow([s for _, s, _ in cols])
    for _, row in board.iterrows():
        w.writerow(["" if pd.isna(row[k]) else row[k] for _, _, k in cols])
    path.write_text(buf.getvalue(), encoding="utf-8-sig")


def _write_xlsx(board, layout, shots_info, common, path: Path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    cols = _columns(layout)
    wb = Workbook()
    ws = wb.active
    ws.title = "leaderboard"
    thin = Side(style="thin", color="BFBFBF")
    thick = Side(style="medium", color="808080")
    fill = lambda hex_: PatternFill("solid", start_color=hex_, end_color=hex_)
    group_fill = {"Model": "D9D9D9", "Overall": "D9D9D9", **CATEGORY_FILL}

    # header rows: group (merged) and sub header
    start = 1
    for i in range(1, len(cols) + 1):
        if i == len(cols) or cols[i][0] != cols[start - 1][0]:
            g = cols[start - 1][0]
            ws.cell(row=1, column=start, value=g)
            if i > start:
                ws.merge_cells(start_row=1, start_column=start, end_row=1, end_column=i)
            for j in range(start, i + 1):
                c = ws.cell(row=1, column=j)
                c.fill = fill(group_fill.get(g, OTHER_FILL))
                c.font = Font(bold=True)
                c.alignment = Alignment(horizontal="center", vertical="center")
                c.border = Border(left=thick if j == start else thin, right=thick if j == i else thin, top=thin, bottom=thin)
            start = i + 1
    group_start = {k for k, (g, _, _) in enumerate(cols) if k == 0 or cols[k - 1][0] != g}
    for j, (g, sub, key) in enumerate(cols, start=1):
        c = ws.cell(row=2, column=j, value=sub)
        c.fill = fill(group_fill.get(g, OTHER_FILL))
        c.font = Font(bold=sub in ("Average", "Overall", "Overall (common tasks)") or g == "Model")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = Border(left=thick if (j - 1) in group_start else thin, right=thin, top=thin, bottom=thick)

    # data
    n_fewshot = 0
    for r, (_, row) in enumerate(board.iterrows(), start=3):
        for j, (g, sub, key) in enumerate(cols, start=1):
            v = row[key]
            c = ws.cell(row=r, column=j, value=None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
            c.border = Border(left=thick if (j - 1) in group_start else thin, right=thin, top=thin, bottom=thin)
            if isinstance(c.value, float):
                c.number_format = "0.0"
                c.alignment = Alignment(horizontal="center")
            if sub in ("Average", "Overall", "Overall (common tasks)"):
                c.font = Font(bold=True)
            shots, base_only = shots_info.get((row["model"], key), (0, False))
            if base_only and c.value is not None:
                c.fill = fill(FEWSHOT_FILL)
                n_fewshot += 1

    # legend
    r = len(board) + 4
    ws.cell(row=r, column=1, value="Legend").font = Font(bold=True)
    c = ws.cell(row=r + 1, column=1, value="few-shot")
    c.fill = fill(FEWSHOT_FILL)
    fs_tasks = sorted({(t, s) for (m, t), (s, b) in shots_info.items() if b})
    ws.cell(row=r + 1, column=2, value="Base model scored with few-shot examples (instruct models are zero-shot on this "
                                       "task): " + ", ".join(f"{t} {s}-shot" for t, s in fs_tasks))
    ws.cell(row=r + 2, column=1, value="Scores")
    ws.cell(row=r + 2, column=2, value="Primary metric on 0-100, mean over repeats. Category 'Average' = mean of the "
                                       "category's datasets the model completed; empty = not run for this model type.")
    ws.cell(row=r + 3, column=1, value="Overall")
    ws.cell(row=r + 3, column=2, value="'Overall' = mean over the model's tasks; 'Overall (common tasks)' = mean over "
                                       f"the {len(common)} tasks every model completed (compare base and instruct on it).")

    ws.column_dimensions["A"].width = 34
    for j in range(2, len(cols) + 1):
        ws.column_dimensions[get_column_letter(j)].width = 12
    ws.column_dimensions["C"].width = 14
    ws.column_dimensions["D"].width = 16
    ws.row_dimensions[2].height = 48
    ws.freeze_panes = "B3"
    wb.save(path)


def _board_records(board, layout):
    out = []
    for _, row in board.iterrows():
        val = lambda k: None if pd.isna(row[k]) else (row[k].item() if hasattr(row[k], "item") else row[k])
        out.append({**{k: val(k) for k, _ in INFO_COLS}, **{k: val(k) for k, _ in OVERALL_COLS},
                    "categories": {c: {"average": val(f"[{c}]"), "tasks": {t: val(t) for t in tasks}}
                                   for c, tasks in layout}})
    return out


def _print_summary(board, layout, status: pd.DataFrame, run_dir: Path, common):
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    print("\n" + "=" * 100)
    print(f"RESULTS  ({run_dir})")
    print("=" * 100)
    if board is None:
        print("no completed tasks")
    else:
        cols = ["model", "model_type", "overall", "overall_common", "tasks_done"] + [f"[{c}]" for c, _ in layout]
        print(board[cols].to_string(index=False))
        print(f"\noverall_common = mean over the {len(common)} tasks every model completed")
    counts = status.status.value_counts().to_dict()
    print(f"\nmodel × task status: {counts}")
    errs = status[(status.status == "error") | (status.repeats_failed > 0)]
    if len(errs):
        print("\nerrors:")
        for _, r in errs.iterrows():
            print(f"  {r.model} × {r.task}: {r.reason}")
    print("\nfiles: leaderboard.xlsx, leaderboard.csv, results_long.csv, by_group.csv, task_status.csv, report.json, raw/")
