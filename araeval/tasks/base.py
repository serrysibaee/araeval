"""Task base class and shared prompt helpers."""
from __future__ import annotations

import random

from ..schema import Sample, TaskSpec
from ..textnorm import ARABIC_LETTERS, LATIN_LETTERS

DEFAULT_MCQ_INSTRUCTION = "السؤال التالي سؤال اختيار من متعدد. اختر الإجابة الصحيحة."
DEFAULT_GEN_INSTRUCTION = ""


class Task:
    def __init__(self, spec: TaskSpec, run_cfg: dict, is_base: bool = False, repeat: int = 0):
        self.spec = spec
        self.cfg = run_cfg
        self.letters = ARABIC_LETTERS if run_cfg.get("letters", "arabic") == "arabic" else LATIN_LETTERS
        self.is_base = is_base        # base models may get their own number of few-shot examples
        self.repeat = repeat          # repeat index: changes the few-shot examples (and MCQ option order)

    def run(self, backend, samples: list[Sample], shots: list[Sample]) -> tuple[list[dict], dict]:
        """Returns (per-sample records, {metric: value}). Implemented by subclasses."""
        raise NotImplementedError

    @property
    def primary_metric(self) -> str:
        raise NotImplementedError

    @property
    def n_shots(self) -> int:
        """Few-shot examples per prompt for this model type."""
        if self.is_base and self.spec.base_fewshot is not None:
            return self.spec.base_fewshot
        return self.spec.num_fewshot or 0

    def varies_with_repeat(self) -> bool:
        """True if a repeat can give a different result. Decoding is greedy, so a prompt that does not change
        between repeats gives the same answer; such tasks are run once."""
        return self.n_shots > 0

    def pick_shots(self, pool: list[Sample], sample: Sample) -> list[Sample]:
        k = self.n_shots
        if not k or not pool:
            return []
        rng = random.Random(f"{self.spec.name}-{sample.id}" + (f"-r{self.repeat}" if self.repeat else ""))
        cands = [s for s in pool if s.id != sample.id and s.question != sample.question
                 and not (sample.cluster and s.cluster == sample.cluster)
                 and not (self.spec.fewshot_same_group and s.group != sample.group)]
        return rng.sample(cands, min(k, len(cands)))
