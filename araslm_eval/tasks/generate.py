"""Free-form generation scored against references (em, numeric_em, f1, contains, rouge, chrf, bleu)."""
from __future__ import annotations

from ..metrics import SAMPLE_METRICS, corpus_scores, mean_stderr, rouge
from .base import Task

LABELS = {"context": "النص:", "question": "السؤال:", "answer": "الإجابة:"}


class GenerateTask(Task):
    @property
    def primary_metric(self):
        return self.spec.primary_metric or (self.spec.metrics[0] if self.spec.metrics else "em")

    @property
    def labels(self) -> dict:
        """Prompt labels; a task can rename them (e.g. الإنجليزية: / العربية: for translation)."""
        return {**LABELS, **(self.spec.labels or {})}

    def base_stop(self) -> list[str]:
        """Base models keep writing new examples after the answer; stop at the next example."""
        lab = self.labels
        starts = {lab["question"]} | ({lab["context"]} if lab["context"] else set())
        return [p + s for s in sorted(starts) for p in ("\n\n", "\n")] + ["\n\n\n"]

    def _body(self, s, answer=None, qa=True):
        lab = self.labels
        parts = []
        if s.context:
            parts.append(f"{lab['context']} {s.context}")
        parts.append(f"{lab['question']} {s.question}" if qa else s.question)
        text = "\n".join(parts)
        if qa:
            text += f"\n{lab['answer']}" + (f" {answer}" if answer is not None else "")
        return text

    def build_prompt(self, s, shots, qa=True):
        """qa=True frames items with labels (needed by base models and few-shot prompts)."""
        blocks = [self.spec.instruction] if self.spec.instruction else []
        for x in shots:
            g = x.gold[0] if isinstance(x.gold, list) else x.gold
            blocks.append(self._body(x, g, qa=True))
        blocks.append(self._body(s, qa=qa))
        return "\n\n".join(blocks)

    def run(self, backend, samples, shots_pool):
        qa = bool(self.n_shots) or not backend.spec.is_instruct
        prompts = [backend.format_prompt(self.build_prompt(s, self.pick_shots(shots_pool, s), qa=qa)) for s in samples]
        # labelled prompts (base models, and few-shot prompts for any model) stop at the next example label;
        # without it, instruct models that continue the few-shot pattern get their invented example scored
        stop = self.base_stop() if qa else None
        outs = backend.generate(prompts, max_new_tokens=self.spec.max_new_tokens, stop=stop)
        outs = [o.strip() for o in outs]
        names = self.spec.metrics or ["em"]
        records = []
        for s, out in zip(samples, outs):
            rec = {"id": s.id, "group": s.group, "output": out, "gold": s.gold}
            for n in names:
                if n in SAMPLE_METRICS:
                    rec[n] = SAMPLE_METRICS[n](out, s.gold)
            if "rouge" in names:
                rec.update(rouge(out, s.gold))
            records.append(rec)
        metrics = {}
        keys = [n for n in names if n in SAMPLE_METRICS] + (["rouge1", "rouge2", "rougeL"] if "rouge" in names else [])
        for k in keys:
            metrics[k], metrics[k + "_stderr"] = mean_stderr([r[k] for r in records])
        metrics.update(corpus_scores(outs, [s.gold for s in samples], names))
        return records, metrics
