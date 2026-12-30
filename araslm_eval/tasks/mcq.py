"""Multiple-choice tasks.

mode = loglik   : score every option by log-likelihood (works for base and instruct models)
         letter -> options listed with letters; target is the letter                     (metric: acc)
         cloze  -> options not shown; target is the option text                          (metrics: acc, acc_norm)
                   task mcq_style choice_text: the text continues the question (story endings, PIQA);
                   otherwise it follows "الإجابة:" (question-answer cloze)
         run config mcq_style: both -> score letter and cloze in one pass and report the better one per
                   model and task (OLMES); letter-only when the options are written inside the question
mode = generate : the options are listed, the model writes an answer, and the letter (or option text) is read from it
                  (metrics: acc, unparsed_rate); answers that cannot be read count as wrong

Repeats: repeat r > 0 shows the options rotated by r positions (CircularEval-style), so the gold answer sits under
different letters and letter-position bias averages out. Items whose options refer to the other options
("all of the above", "جميع ما سبق") keep their order. Cloze prompts do not show the options, so they do not change.
"""
from __future__ import annotations

import dataclasses
import re

from ..metrics import mean_stderr
from ..textnorm import AR_LETTER_ALIASES, ARABIC_LETTERS, LATIN_LETTERS, normalize_arabic
from .base import DEFAULT_MCQ_INSTRUCTION, Task


def _gold_index(s):
    return s.gold if isinstance(s.gold, int) else min(s.gold)


# options that only make sense in their original position
POSITIONAL = re.compile(r"ما سبق|مما سبق|ما ذكر|مما ذكر|كل ما|جميع ما|جميع الإجابات|جميع الاجابات|كل الإجابات|"
                        r"كل الاجابات|كلا الخيارين|الخيارين|above|all of the|none of the|both", re.I)


def rotate(s, shift: int):
    """The sample with its options rotated left by `shift` (gold indices follow); (sample, applied shift)."""
    n = len(s.choices)
    k = shift % n if n else 0
    if not k or s.meta.get("choices_in_question") or any(POSITIONAL.search(str(c)) for c in s.choices):
        return s, 0
    choices = s.choices[k:] + s.choices[:k]
    gold = {(g - k) % n for g in s.gold} if isinstance(s.gold, set) else (s.gold - k) % n
    return dataclasses.replace(s, choices=choices, gold=gold), k


# ---------- reading a generated answer ----------
# Bump when prompts or answer reading of generate mode change, so that cached generated results are re-run.
# 2 (Dec 2026): options are always listed; bold and quoted letters and alef without hamza are read.
GENERATE_FORMAT = 2
THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.S)
MARKUP = re.compile(r"[*_`\"'«»“”‘’﴿﴾$]")
NEXT_QUESTION = re.compile(r"\n\s*السؤال\s*:")
LETTER_VARIANTS = {"أ": "[أاإآ]", "هـ": "هـ?", "ي": "[يى]"}
LETTER_NAMES = {"ألف": 0, "الف": 0, "باء": 1, "جيم": 2, "دال": 3, "هاء": 4}
LETTER_END = r"(?=$|[\s.):\]،,؛;\-–—/|!؟?])"
STATED = (r"(?:(?:الإجابة|الاجابة|إجابة|اجابة|الجواب|answer)"
          r"(?:\s+(?:الصحيحة|الصحيح|النهائية|هي|هو|الخيار|الحرف|is|the|option|letter))*"
          r"|(?:الصحيحة|الصحيح)\s+(?:هي|هو)(?:\s+(?:الخيار|الحرف))?|correct\s+(?:option|choice|letter)\s+is)")


class MCQTask(Task):
    @property
    def primary_metric(self):
        if self.cfg.get("mcq_style") == "both":
            return "acc"                      # the better of letter acc and cloze acc_norm
        return self.spec.primary_metric or "acc"

    def mode_for(self, backend_spec, supports_loglik=True) -> str:
        mode = self.cfg.get("mcq_mode", "loglik")
        if mode == "auto":
            mode = "generate" if backend_spec.is_instruct else "loglik"
        return mode if supports_loglik else "generate"

    def varies_with_repeat(self, mode="loglik") -> bool:
        """Repeats rotate the options, which changes the prompt whenever the options are listed in it."""
        shows_options = "letter" in self.formulations(mode) and not self.spec.fields.get("choices_in_question")
        return super().varies_with_repeat() or shows_options

    def formulations(self, mode="loglik") -> list[str]:
        if mode == "generate":
            return ["letter"]                             # the prompt asks for a letter, so it must list the options
        own = "cloze" if self.spec.mcq_style == "choice_text" else "letter"
        if self.cfg.get("mcq_style", "task") != "both":
            return [own]
        if self.spec.fields.get("choices_in_question"):   # option texts are only inside the question
            return ["letter"]
        return ["letter", "cloze"]

    # ---------- prompt building ----------
    def _body(self, s, with_answer=False, form="letter"):
        parts = [f"النص: {s.context}"] if s.context else []
        if form == "cloze" and self.spec.mcq_style == "choice_text":
            parts.append(s.question)
            text = "\n".join(p for p in parts if p)
            return text + (f" {s.choices[_gold_index(s)]}" if with_answer else "")
        parts.append(f"السؤال: {s.question}" if s.question else "")
        if form == "letter" and not s.meta.get("choices_in_question"):
            parts += [f"{self.letters[i]}. {c}" for i, c in enumerate(s.choices)]
        text = "\n".join(p for p in parts if p) + "\nالإجابة:"
        if with_answer:
            g = _gold_index(s)
            text += f" {s.choices[g] if form == 'cloze' else self.letters[g]}"
        return text

    def build_prompt(self, s, shots, generate=False, form=None):
        form = form or self.formulations()[0]
        instr = self.spec.instruction if self.spec.instruction is not None else (
            "" if form == "cloze" else DEFAULT_MCQ_INSTRUCTION)
        if generate:
            instr = (instr + "\n" if instr else "") + "أجب بحرف الخيار الصحيح فقط."
        blocks = [instr] if instr else []
        blocks += [self._body(x, with_answer=True, form=form) for x in shots]
        blocks.append(self._body(s, form=form))
        return "\n\n".join(blocks)

    # ---------- answer extraction for generate mode ----------
    def extract(self, text, n):
        """Index of the option letter the model answered with, or None. In order: the last stated answer
        ("الإجابة: ب"), a letter at the start, a single letter in brackets or after "الخيار"."""
        t = MARKUP.sub("", THINK.sub(" ", text)).strip()
        nxt = NEXT_QUESTION.search(t)
        if nxt and nxt.start():
            t = t[:nxt.start()]                 # the model went on to invent another question
        arabic = "|".join(LETTER_VARIANTS.get(x, x) for x in ARABIC_LETTERS[:n])
        latin = "".join(LATIN_LETTERS[:n])
        letter = f"(?P<ar>{arabic})|(?P<la>[{latin}])"

        def index(m):
            return AR_LETTER_ALIASES[m["ar"]] if m["ar"] else LATIN_LETTERS.index(m["la"])

        stated = [m for m in re.finditer(rf"(?i:{STATED})\s*(?P<colon>[:：])?\s*[(\[]?\s*(?:{letter}){LETTER_END}", t)
                  # a cut-off "الإجابة ا[لصحيحة]" is not the letter alef
                  if m["ar"] != "ا" or m["colon"] or m.end() < len(t)]
        if stated:
            return index(stated[-1])
        m = re.match(rf"[(\[]?\s*(?:(?P<ar>{arabic}){LETTER_END}|(?P<la>[{latin}])(?=$|[\n.):\]،,]))", t)
        if m:
            return index(m)
        if len(t) == 1 and t.upper() in latin:
            return LATIN_LETTERS.index(t.upper())
        m = re.match(rf"({'|'.join(LETTER_NAMES)}){LETTER_END}", t)
        if m and LETTER_NAMES[m[1]] < n:
            return LETTER_NAMES[m[1]]
        found = {index(m) for p in (rf"[(\[]\s*(?:{letter})\s*[)\]]", rf"(?:الخيار|الحرف|[Oo]ption)\s*(?:{letter}){LETTER_END}")
                 for m in re.finditer(p, t)}
        return found.pop() if len(found) == 1 else None

    def _extract_by_text(self, text, choices):
        """The option whose text the model wrote, if it is exactly one. Short options must match whole words."""
        nt = f" {normalize_arabic(THINK.sub(' ', text))} "
        norm = [normalize_arabic(c) for c in choices]
        hits = [i for i, c in enumerate(norm) if c and (c if len(c) > 3 else f" {c} ") in nt]
        hits = [i for i in hits if not any(norm[i] != norm[j] and norm[i] in norm[j] for j in hits)]
        return hits[0] if len(hits) == 1 else None

    # ---------- run ----------
    def _score(self, form, ll, s, golds):
        pred = max(range(len(ll)), key=lambda i: ll[i])
        out = {"pred": pred, "acc": float(pred in golds), "logliks": [round(x, 4) for x in ll]}
        if form == "cloze":
            norm = [l / max(len(c), 1) for l, c in zip(ll, s.choices)]
            out["pred_norm"] = max(range(len(ll)), key=lambda i: norm[i])
            out["acc_norm"] = float(out["pred_norm"] in golds)
        return out

    def run(self, backend, samples, shots_pool):
        mode = self.mode_for(backend.spec, backend.supports_loglikelihood)
        forms = self.formulations(mode)
        records = []
        metrics = {"mode": mode}
        shifts = {}
        if self.repeat:
            rotated = []
            for s in samples:
                s, k = rotate(s, self.repeat)
                shifts[s.id] = k
                rotated.append(s)
            samples = rotated
            metrics["rotated_share"] = sum(1 for k in shifts.values() if k) / max(len(samples), 1)
        if mode == "loglik":
            lead = "" if backend.spec.is_instruct and backend.format_prompt("x") != "x" else " "
            reqs, spans = [], []
            for s in samples:
                shots = self.pick_shots(shots_pool, s)
                for form in forms:
                    p = backend.format_prompt(self.build_prompt(s, shots, form=form))
                    targets = [lead + (c if form == "cloze" else self.letters[i]) for i, c in enumerate(s.choices)]
                    spans.append((len(reqs), len(targets)))
                    reqs += [(p, t) for t in targets]
            lls = backend.loglikelihood(reqs)
            spans = iter(spans)
            for s in samples:
                golds = s.gold if isinstance(s.gold, set) else {s.gold}
                rec = {"id": s.id, "group": s.group, "gold": sorted(golds)}
                for form in forms:
                    st, k = next(spans)
                    scored = self._score(form, lls[st:st + k], s, golds)
                    rec.update(scored if len(forms) == 1 else {f"{key}_{form}": v for key, v in scored.items()})
                if self.repeat:
                    rec["shift"] = shifts[s.id]      # options rotated by this many positions (pred/gold are rotated)
                records.append(rec)
            if len(forms) > 1:
                # OLMES: keep the formulation that works better for this model on this task
                letter = sum(r["acc_letter"] for r in records) / max(len(records), 1)
                cloze = sum(r["acc_norm_cloze"] for r in records) / max(len(records), 1)
                best = "letter" if letter >= cloze else "cloze"
                for r in records:
                    r["pred"], r["acc"] = ((r["pred_letter"], r["acc_letter"]) if best == "letter"
                                           else (r["pred_norm_cloze"], r["acc_norm_cloze"]))
                metrics["formulation"] = best
            else:
                metrics["formulation"] = forms[0]
        else:
            prompts = [backend.format_prompt(self.build_prompt(s, self.pick_shots(shots_pool, s), True, form=forms[0]))
                       for s in samples]
            outs = backend.generate(prompts, max_new_tokens=self.cfg.get("mcq_max_new_tokens", 32))
            for s, out in zip(samples, outs):
                pred = self.extract(out, len(s.choices))
                if pred is None:
                    pred = self._extract_by_text(out, s.choices)
                golds = s.gold if isinstance(s.gold, set) else {s.gold}
                records.append({"id": s.id, "group": s.group, "pred": pred, "gold": sorted(golds),
                                "acc": float(pred in golds), "output": out, "unparsed": pred is None,
                                **({"shift": shifts[s.id]} if self.repeat else {})})
        for key in sorted({k for r in records for k in r if k.startswith("acc")}):
            metrics[key], metrics[key + "_stderr"] = mean_stderr([r[key] for r in records if key in r])
        if mode == "generate":
            metrics["unparsed_rate"] = sum(r["unparsed"] for r in records) / max(len(records), 1)
        return records, metrics
