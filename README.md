# araeval: generic evaluation of Arabic-capable (small) language models

Give it **a list of models** and **a list of tasks** (datasets + field mappings). It runs every model on every task and writes CSV/JSON reports.

```
models.yaml / .csv / .txt  ─┐
                            ├─► Runner ─► backend (vLLM | HF | OpenAI-compatible)
configs/tasks.yaml ─────────┘      │
                                   ├─► task type: mcq | generate | ifeval | judge
                                   └─► results/<run>/raw/…  ─►  report (CSV / JSON + terminal summary)
```

## Install (Linux GPU server)

```bash
git clone https://github.com/serrysibaee/araeval.git && cd araeval
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"                # core + vLLM + judge clients (or: pip install -r requirements.txt)
hf auth login                          # or: export HF_TOKEN=hf_...  (gated models: Gemma, Llama, Tiny Aya…)
export ANTHROPIC_API_KEY=...           # only if you run judge tasks with Claude
python tests/test_core.py              # offline sanity check (no downloads)
```

Run commands from the repo root (`configs/` paths are relative to it). After `pip install -e .`
the `araeval` command is equivalent to `python -m araeval`.

## Run

```bash
# list registered tasks (51 enabled / 64; 20 tagged full)
python -m araeval list

# check data mappings: loads each selected dataset and prints one rendered prompt + gold (no model)
python -m araeval check --select full

# the <=4B study: 20 selected tasks x core+control models, 3 repeats (docs/full_eval_selection.md,
# docs/evaluation_guide.md)
python -m araeval models --config configs/run_full_le4b.yaml          # preview which models will run
python -m araeval run --config configs/run_full_le4b.yaml --limit 20 --repeats 1 --name smoke   # quick pass first
python -m araeval run --config configs/run_full_le4b.yaml

# several GPUs: one process per GPU, same run name, every n-th model each
CUDA_VISIBLE_DEVICES=0 python -m araeval run --config configs/run_full_le4b.yaml --shard 0/3
CUDA_VISIBLE_DEVICES=1 python -m araeval run --config configs/run_full_le4b.yaml --shard 1/3
CUDA_VISIBLE_DEVICES=2 python -m araeval run --config configs/run_full_le4b.yaml --shard 2/3
python -m araeval report results/full_le4b_2026-12                    # combined report when all have finished

# any other selection
python -m araeval run --models configs/models.yaml --model-select core --model-exclude base --select full

# include paid LLM-judge tasks (AraGen, Aya, Fann-or-Flop explanations, ALARB; all supplementary)
python -m araeval run --config configs/run_example.yaml --allow-judge

# rebuild the report from an existing run directory
python -m araeval report results/slm_core_2026-10
```

Runs **resume**: every finished model × task is cached under `raw/`. Re-running skips them (`--force` recomputes).
A cached result is reused only if the settings that produced it are unchanged (task spec, model spec, `limit`,
`mcq_style`, letters…); otherwise it is re-run and the log says what changed (e.g. `run.limit: 20 -> None`), so a
`--limit` pass and the full run can share a run name safely. Skipped pairs are re-checked on every run.
Unfinished tasks resume mid-dataset too: model answers are saved every 256 requests to `raw/<model>/<task>.partial.jsonl`
(deleted once the task finishes). Each model × task shows a progress bar with ETA.

**Repeats** (`repeats: 3` / `--repeats 3`): every model × task whose prompt can change between repeats runs n times
and the report shows the mean (`n_repeats`, `repeat_std` in `results_long.csv`). Repeat r draws other few-shot examples
and shows multiple-choice options rotated by r positions (the gold answer moves to other letters; options such as
"all of the above" keep their place). Decoding is greedy, so zero-shot generation, IFEval and options-in-question MCQs
would repeat exactly and run once; cloze answers are reused across repeats. Repeat files are `raw/<model>/<task>.r<k>.*`.

**Loading:** if vLLM cannot load a model, the runner retries it on the HF backend (`hf_fallback: true`), and models
set to `backend: hf` run after the vLLM ones, because vLLM needs most of the GPU memory free when it starts.

Every result also records the environment that produced it (`env` in `raw/<model>/<task>.metrics.json`: araeval,
torch, transformers, vLLM and datasets versions, GPU, backend, dtype, context length, and the Hub commit of the
model and the dataset). `report.json` lists the distinct stacks under `environments`, and the summary warns when
results come from more than one.

## Inputs

**Models** — any of:
- `configs/models.yaml`: `{name, path, type: base|instruct, backend, max_model_len, tier, …}`
- a candidates CSV (e.g. `slm_candidates.csv` with `base_id` / `instruct_id` columns): every `base_id` / `instruct_id` becomes one model
- a `.txt` file with one HF repo id per line (instruct is guessed from names containing instruct/chat/-it)

Select models with `model_select` / `--model-select` (names, `set` = core/extended/control, family, tier, base/instruct)
and drop some with `model_exclude` (e.g. `edge_total_gt4b` for a strict 4.0B total cap). `configs/models.yaml` is
generated by `selection/collect_models_le4b.py` in the research folder; per-model `chat_template_kwargs`
(e.g. `{enable_thinking: false}`) are passed to the chat template, and `prompt_suffix` is appended after the
generation prompt (e.g. `</think>` to close the think block that reasoning-only templates always open). Chat prompts
are tokenized exactly as the template renders them (no extra BOS); raw base-model prompts get the tokenizer's BOS.

**Tasks** — `configs/tasks.yaml`, selected with `--select` by name, tag (`full`, `supplementary`, `dialect`, `linguistic`, …)
or category (Knowledge, Culture & dialects, Linguistic competence, Reasoning, Instruction & generation, Trust & safety).

## How each task type is scored

| type | used for | scoring |
|---|---|---|
| `mcq` | exams, culture, dialect MCQ, reading comp., linguistics | `loglik` (default): log-likelihood of each option letter (or option text for completion tasks: acc + length-normalised acc_norm). Works for base **and** instruct models, so all models are comparable. With `mcq_style: both` every task is scored two ways in one pass, **letter** (options listed, target = letter) and **cloze** (options hidden, target = option text after `الإجابة:`, normalised per character), and `acc` is the better of `acc_letter` and `acc_norm_cloze` for that model and task (OLMES); both stay in the results and `formulation` says which one was used. Small models often sit near chance with letters. `generate`: the model answers and the letter is extracted (`unparsed_rate` reported). |
| `generate` | extractive QA, GSM8K, GEC, MT, summarisation | `em`, `numeric_em`, token `f1`, `contains`, `rouge` (Arabic-safe), corpus `chrf` / `bleu` (sacrebleu). `num_fewshot` examples for every model, `base_fewshot` for base models only (they need examples to know the output format), drawn from `fewshot_split` and never the item itself |
| `ifeval` | Arabic IFEval | 23 rule checkers incl. Arabic-specific (tashkeel, letter frequency, pronoun lists); prompt/instruction-level strict + loose accuracy |
| `judge` | AraGen 3C3H, poetry explanation, Aya, ALARB | model answers, then an LLM judge (Claude by default) scores against the reference with a rubric; cached in `judge_cache.jsonl` |

Arabic handling: answers and references are normalised (diacritics, tatweel, alef/ya/ta-marbuta, Arabic-Indic digits) before string metrics; option letters default to أ ب ج د هـ (`letters: latin` for A B C D).

`requires: instruct` tasks (IFEval, judge tasks, GEC…) are **skipped** for base models and reported as such.

## Outputs (`results/<run_name>/`)

| file | content |
|---|---|
| `leaderboard.xlsx` | models × the six categories, each with its average and its datasets underneath; base-model few-shot cells coloured; legend below |
| `leaderboard.csv` | the same table with two header rows (category, dataset) |
| `results_long.csv` | every metric: model, task, category, metric, value (mean over repeats), stderr, repeat_std, n_repeats, num_fewshot, formulation |
| `by_group.csv` | per-subject / per-dialect / per-config breakdown |
| `task_status.csv` | ok / skipped / error with the reason for every model × task, plus backend, dtype, GPU |
| `report.json` | all of the above + run config, metadata and the software/hardware stacks used |
| `raw/<model>/<task>.samples.jsonl` | per-item predictions, outputs, log-likelihoods, `cluster` (error analysis, clustered standard errors) |
| `raw/<model>/<task>.metrics.json` | task metrics + the `settings` and `fingerprint` used for caching + `env` |

Category columns are unweighted means over the category's tasks a model completed, `overall` is the mean over all
its tasks, and `overall_common` the mean over the tasks every model on the board completed (base models skip IFEval,
so compare base and instruct models on `overall_common`; the board is sorted by it).

## Adding a dataset

Add an entry to `configs/tasks.yaml`:

```yaml
- name: my_mcq
  hf_id: org/dataset
  type: mcq
  category: Knowledge & exams
  configs: all            # or [cfg1, cfg2] / omit for default / "re:<regex>"
  split: test
  fields:
    question: question                       # column, dotted path (a.b) or template "{col1}\n{col2}"
    context: passage
    choices: [opt_a, opt_b, opt_c, opt_d]     # or a list/dict column, or {fixed: [...]}
    answer: label
    answer_format: index0                    # letter | arabic_letter | index0 | index1 | text | map | index_list0
    cluster: passage_id                      # optional: items sharing a passage / source question ("{_row}" =
                                             # row position, for configs that are row-aligned translations)
  group_by: subject
  tags: [mine]
```

If the mapping cannot express the dataset, write a function in `araeval/preprocessors.py` that returns
`{question, context, choices, gold, group, meta}` (or `None` to drop the row) and set `preprocess: <function>`.
Run `python -m araeval check --select my_mcq` to see the rendered prompt and gold answer before running models.

A new **task type** = subclass `araeval/tasks/base.py:Task`, implement `run()`, register it in `araeval/tasks/__init__.py`.

## Known limitations

- 14 registered datasets are disabled with a stated reason (`python -m araeval list`): missing answer columns, gated schemas, index-only "verified" releases, or scorers not yet written (FLORES pairing, ABBL, BLEnD; XL-Sum still needs a loading script).
- Mapping caveats are carried into `task_status.csv` (`needs_check`): Nahw-MCQ has no answer column (option A assumed correct), INCLUDE answer indexing assumed 0-based, QALB scored with chrF/F1 rather than the official M2 scorer.
- `loglik` MCQ needs a backend with log-probabilities (vLLM, HF). OpenAI-compatible servers fall back to `generate` mode.
- On Windows, 4 AlGhafa-Native configs fail with a path-length error in the HF cache (long config names); this does not occur on Linux.

## Tested

- `python tests/test_core.py`: 23 offline tests (normalisation, metrics, gold formats, field mapping, letter extraction, 23 IFEval checkers, dummy end-to-end, resume, model selection, letter + cloze scoring, settings-aware cache, chat-prompt BOS and suffix, option rotation, repeats with cloze reuse,
  base few-shot selection, HF fallback, category-grouped leaderboard).
- 2026-12-02: SmolLM2-135M base + instruct × 6 tasks (MCQ, TyDi QA, WMT24++, XL-Sum, IFEval), 2 repeats, HF backend.
- 2026-11-16: SmolLM2-135M base + instruct × 5 full-suite tasks with `mcq_style: both` (HF backend); HF log-likelihoods match an unbatched full-logits reference exactly in float32.
- `python -m araeval check --select all`: every enabled task loaded from the Hub and rendered (2026-10-21).
- CPU smoke run: SmolLM2-135M base + instruct × 8 tasks (loglik MCQ, choice-text MCQ, extractive QA, 5-shot GSM8K, IFEval, skip rules, report).
