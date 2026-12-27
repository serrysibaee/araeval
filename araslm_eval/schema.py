"""Core data structures shared by loaders, tasks, backends and the runner."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Sample:
    """One evaluation item in canonical form, whatever the source dataset looked like."""
    id: str
    question: str = ""                      # main input text (question, prompt, source sentence...)
    context: str = ""                       # optional passage shown before the question
    choices: list[str] = field(default_factory=list)   # MCQ options (empty for generation tasks)
    gold: Any = None                        # MCQ: int index or set of indices; generation: str or list[str]
    group: str = ""                         # breakdown key (subject, dialect, config...)
    cluster: str = ""                       # items sharing a passage / source question (clustered standard errors)
    meta: dict = field(default_factory=dict)  # anything task-specific (IFEval kwargs, judge rubric...)


@dataclass
class ModelSpec:
    name: str                                # display name in reports
    path: str                                # HF repo id, local path, or API model id
    type: str = "base"                       # base | instruct
    backend: str = "auto"                    # auto | vllm | hf | openai | dummy
    dtype: str = "auto"
    max_model_len: int | None = None
    tensor_parallel_size: int = 1
    trust_remote_code: bool = False
    revision: str | None = None
    batch_size: int = 8                      # HF backend only
    load_in_4bit: bool = False               # HF backend only (bitsandbytes)
    api_base: str | None = None              # openai backend
    api_key_env: str = "OPENAI_API_KEY"      # openai backend
    system_prompt: str | None = None         # instruct models only
    chat_template_kwargs: dict = field(default_factory=dict)  # e.g. {enable_thinking: false} for Qwen3/3.5
    gpu_memory_utilization: float = 0.85     # vLLM only: share of GPU memory it reserves
    prompt_suffix: str = ""                   # instruct models only: text appended after the chat template's
                                             # generation prompt, e.g. "</think>" to close a think block that
                                             # reasoning-only templates always open
    meta: dict = field(default_factory=dict)  # tier, arabic_category, family... copied into reports

    @property
    def is_instruct(self) -> bool:
        return self.type == "instruct"


@dataclass
class TaskSpec:
    name: str
    hf_id: str
    type: str                                # mcq | generate | ifeval | judge
    category: str = ""
    configs: Any = None                      # None -> default config; list; "all"; "re:<regex>"
    split: str = "test"
    fewshot_split: str | None = None         # split the few-shot examples come from (may equal `split`)
    num_fewshot: int = 0                     # examples in every prompt
    base_fewshot: int | None = None          # base models only: overrides num_fewshot (base models need examples
                                             # to know the output format; instruct models stay at num_fewshot)
    fewshot_same_group: bool = False         # take few-shot examples from the item's own group (e.g. language pair)
    revision: str | None = None              # dataset revision, e.g. refs/convert/parquet for script-only repos
    labels: dict = field(default_factory=dict)  # generate tasks: prompt labels {context, question, answer}
    fields: dict = field(default_factory=dict)
    filters: dict = field(default_factory=dict)
    preprocess: str | None = None            # name of a function in araslm_eval.preprocessors
    group_by: str | None = None              # column name, or "config"
    limit: int | None = None                 # cap items (also settable per run)
    instruction: str | None = None           # task-specific instruction prepended to every prompt
    mcq_style: str = "letter"                # letter | choice_text (log-likelihood target)
    metrics: list = field(default_factory=list)      # generate tasks: em, numeric_em, f1, contains, chrf, bleu, rouge
    primary_metric: str | None = None
    max_new_tokens: int = 256
    requires: str | None = None              # "instruct" -> skipped for base models
    judge_rubric: str | None = None          # judge tasks: name of a rubric in araslm_eval.judges.rubrics
    enabled: bool = True
    disabled_reason: str = ""
    needs_check: str = ""                    # mapping caveat shown in reports
    exclude_items: str | None = None         # JSON file (next to the registry) with item ids left out of every
                                             # score, e.g. questions that another dataset of the suite contains
    trust_remote_code: bool = False
    tags: list = field(default_factory=list)  # e.g. [core, dialect, linguistic] for selection
    data_files: dict | None = None           # {split: "path/in/repo.parquet"} to bypass broken splits
    source_name: str = ""                    # row name in arabic_eval_datasets_detailed.csv
