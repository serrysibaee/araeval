# AraSLM-Eval

Evaluation of Arabic-capable small language models. Give it a list of models and a list of datasets; it runs every
model on every dataset with one protocol and writes a leaderboard, per-subject and per-dialect scores, and confidence
intervals for scores, ranks and differences between models.

It contains **AraSLM-20**, a suite of 20 Arabic datasets in six categories that needs no LLM judge, and the list of
models of the accompanying study.

What it does that general harnesses do not do out of the box:

- scores every multiple-choice item as a **letter** and as a **cloze** (option text) question in one run and keeps the
  better formulation per model and dataset, as in OLMES;
- **rotates the options** and redraws the few-shot examples across repeats, so a preference for one letter averages out;
- uses the **same protocol for base and instruct models**, with worked examples only where base models need them;
- reports **paired bootstrap intervals** and resamples items that share a passage or source question together;
- checks 23 types of **Arabic instructions**, including diacritics, letter frequency and pronoun lists;
- reuses a stored answer only if every setting that produced it is unchanged, and resumes interrupted datasets.

## Install

```bash
git clone <repository> && cd araslm-eval
pip install -e ".[all]"            # with vLLM and the optional judge clients; plain `pip install -e .` uses Transformers
hf auth login                      # or: export HF_TOKEN=...   (gated models and datasets)
python tests/test_core.py          # offline tests, about 15 seconds
```

Run commands from the repository root. `araslm-eval` and `python -m araslm_eval` are the same.

## Evaluate your model on AraSLM-20

```bash
echo "org/my-model-1B-instruct" > my_models.txt            # one Hub id per line
python -m araslm_eval check --select full                  # loads the 20 datasets, prints one prompt each, no model
python -m araslm_eval run --config configs/run_full_le4b.yaml --models my_models.txt --model-select all \
    --name my_run --limit 100 --repeats 1                  # quick screening: 100 items per dataset
python -m araslm_eval run --config configs/run_full_le4b.yaml --models my_models.txt --model-select all --name my_run
```

The quick pass and the full run can share a name: results are recomputed when a setting such as `limit` changes.

## Reproduce the study

```bash
python -m araslm_eval models --config configs/run_full_le4b.yaml       # the models that will run
python -m araslm_eval run --config configs/run_full_le4b.yaml          # 20 datasets, 3 repeats; about 126 GPU-hours on one A100 80GB

# several GPUs: one process each, same configuration, every n-th model
CUDA_VISIBLE_DEVICES=0 python -m araslm_eval run --config configs/run_full_le4b.yaml --shard 0/2
CUDA_VISIBLE_DEVICES=1 python -m araslm_eval run --config configs/run_full_le4b.yaml --shard 1/2
python -m araslm_eval report results/full_le4b_2026-12                 # combined report when both have finished
```

## Commands

| command | what it does |
|---|---|
| `list` | the registered datasets with type, category and state |
| `check` | loads the selected datasets and prints one prompt and its gold answer |
| `models` | the models a configuration selects |
| `run` | evaluates, then writes the report; finished pairs are skipped (`--force` repeats them) |
| `report <run>` | rebuilds the report and the intervals (`--no-intervals`, `--n-boot N`) |
| `rescore <run>` | applies the current scoring rules to stored outputs; for runs made before version 0.4.0 |

## Scoring

| type | datasets | score |
|---|---|---|
| `mcq` | exams, culture, dialects, reading, linguistics | log-likelihood of the answer letter, and of each option text divided by its length in characters; the better of the two accuracies. `mcq_mode: generate` lists the options, asks for the letter and reads it from the generated text instead (use `--mcq-max-new-tokens 512` for models that reason first) |
| `generate` | extractive QA, GSM8K, translation, summarisation | exact match, last number, token F1, ROUGE for Arabic script, chrF++ or BLEU |
| `ifeval` | Arabic IFEval | prompt-level and instruction-level accuracy, strict and loose |
| `judge` | AraGen, Aya, poetry explanations, ALARB | an LLM judge with a rubric; paid API, off unless `--allow-judge` |

- Decoding is greedy. Repeats differ only in option order and few-shot examples; experiments whose prompt cannot change run once.
- Prompts with labelled examples stop at the next example label for every model.
- Instruct prompts use the model's chat template unchanged. Templates that always open a reasoning block are closed with
  `prompt_suffix`; other switches go in `chat_template_kwargs`.
- `exclude_items` leaves items out of every score. AraSLM-20 uses it for 1,415 ArabicMMLU questions that INCLUDE or
  MadinahQA also contain, so that each question counts once.
- If vLLM cannot load a model, the run falls back to Transformers.

## Output (`results/<run>/`)

| file | content |
|---|---|
| `leaderboard.xlsx`, `leaderboard.csv` | models by categories and datasets |
| `intervals.csv` | overall score and rank of each model with 95% intervals |
| `intervals_by_task.csv`, `pairwise.csv` | intervals per dataset, and for the difference between every two models |
| `results_long.csv`, `by_group.csv` | every metric; scores per subject, dialect or country |
| `task_status.csv`, `report.json` | state and reason of every experiment; everything in one file, with software and hardware |
| `raw/<model>/<task>.samples.jsonl` | answer, prediction and log-likelihoods of every item |

`overall_common` averages the datasets that every model completed; use it to compare base and instruct models. The
intervals describe the choice of items only, not prompt wording or hardware.

## Add a dataset

```yaml
- name: my_mcq
  hf_id: org/dataset
  type: mcq
  category: Knowledge
  split: test
  fields:
    question: question                      # column, dotted path or template "{col1}\n{col2}"
    choices: [opt_a, opt_b, opt_c, opt_d]   # or one list column
    answer: label
    answer_format: index0                   # letter | arabic_letter | index0 | index1 | text | map | index_list0
    cluster: passage_id                     # optional: items that belong together
  group_by: subject
  tags: [mine]
```

Add the entry to `configs/tasks.yaml` and run `python -m araslm_eval check --select my_mcq`. If the mapping cannot
express the dataset, write a function in `araslm_eval/preprocessors.py`. A new task type is a subclass of
`araslm_eval/tasks/base.py:Task`.

## Limits

- 13 of the 64 registered datasets are disabled; `list` gives the reason for each.
- Likelihood scoring needs vLLM or Transformers. OpenAI-compatible servers fall back to generated letters.
- Tested on Linux with NVIDIA GPUs; the tests and `report` also run on Windows.

## Documentation

`docs/full_eval_selection.md` (how datasets and models were chosen), `docs/dataset_selection.csv` (decision for every
candidate), `docs/evaluation_guide.md` (settings per dataset), `docs/slm_eval_practices.md` (background).

## Licence

Code: MIT. The datasets keep their own licences, several of which allow non-commercial use only.
