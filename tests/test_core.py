"""Offline unit tests (no downloads): python -m pytest tests  (or python tests/test_core.py)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from araslm_eval.data import resolve_gold, extract_choices, render, to_samples
from araslm_eval.metrics import exact_match, numeric_em, token_f1, rouge, contains
from araslm_eval.schema import ModelSpec, TaskSpec
from araslm_eval.tasks.ifeval_checks import REGISTRY
from araslm_eval.tasks.mcq import MCQTask
from araslm_eval.textnorm import letter_index, normalize_arabic


def test_normalize():
    assert normalize_arabic("أَحْمَدُ  يُحِبُّ الْقِرَاءَةَ.") == "احمد يحب القراءه"
    assert normalize_arabic("٢٠٢٦") == "2026"


def test_letters():
    assert letter_index("ب") == 1 and letter_index("هـ") == 4 and letter_index("C") == 2 and letter_index("(أ)") == 0


def test_metrics():
    assert exact_match("القاهرة", ["القاهره"]) == 1.0
    assert numeric_em("إذن الناتج هو ٧٢ مشبكاً", "... #### 72") == 1.0
    assert numeric_em("1,250", "#### 1250") == 1.0
    assert token_f1("صحابي من صحابة الرسول", ["صحابي من صحابة رسول الإسلام"]) > 0.5
    assert contains("الصواب: رؤساءكم", "رؤساءكم") == 1.0
    assert rouge("ذهب الولد الى المدرسة", "ذهب الولد إلى المدرسة صباحا")["rougeL"] > 0.8


def test_gold_formats():
    ch = ["a", "b", "c", "d"]
    assert resolve_gold("C", "letter", ch, None) == 2
    assert resolve_gold("ج", "arabic_letter", ch, None) == 2
    assert resolve_gold("3", "index1", ch, None) == 2
    assert resolve_gold("c", "text", ch, None) == 2
    assert resolve_gold("[2, 3]", "index_list0", ch, None) == {2, 3}


def test_field_mapping():
    row = {"options": "{'arabic_keys': ['أ','ب'], 'text': [' x', ' y']}", "answer_key": "{'english_answer_key': 'B'}",
           "s": "stmt", "should_discard": "No"}
    spec = TaskSpec(name="t", hf_id="-", type="mcq",
                    fields={"question": "s", "choices": "options", "answer": "answer_key.english_answer_key"},
                    filters={"should_discard": "No"})
    [s] = to_samples(spec, [(None, row)])
    assert s.choices == ["x", "y"] and s.gold == 1 and s.question == "stmt"
    assert render({"a": "1", "b": "2"}, "{a}+{b}") == "1+2"
    assert extract_choices({"A": "x", "B": "None", "C": "z"}, ["A", "B", "C"], None) == ["x", "z"]


def test_mcq_extract():
    t = MCQTask(TaskSpec(name="t", hf_id="-", type="mcq"), {"letters": "arabic"})
    assert t.extract("الإجابة الصحيحة هي: ج", 4) == 2
    assert t.extract("(ب) لأن ...", 4) == 1
    assert t.extract("Answer: D", 4) == 3
    assert t.extract("لا أعرف", 4) is None


def test_mcq_extract_written_styles():
    t = MCQTask(TaskSpec(name="t", hf_id="-", type="mcq"), {"letters": "arabic"})
    for text, want in {"**ب**": 1, " **ب.**": 1, "الإجابة: **ج**": 2, "الخيار الصحيح هو:\n\n**أ)**": 0, '"د"': 3, "«ب»": 1, "ا": 0,
                       "ه": 4, "دال - ١٢٥": 3, "d": 3, "ب- الرياض": 1, "<think>\n\n</think>\n\nب": 1, "الجملة الصحيحة هي أ. نص": 0,
                       "د\nالإجابة: ب. نص": 1, "ب\n\nالسؤال: سؤال آخر\nالإجابة: د": 1, "كلمة قريبة منها (ج)": 2,
                       # not an answer: English prose, a list of the options that is cut off, a cut-off word, no letter
                       "A square is a shape": None, "We must choose. The options are:\n\nA. نص\nB. نص": None,
                       "الخيارات هي:\nأ. نص": None, "نص\n\nالإجابة ا": None, "الإجابة:": None, "": None}.items():
        assert t.extract(text, 5) == want, (text, t.extract(text, 5))
    assert t.extract("هـ", 4) is None                                       # not one of the four options
    assert t._extract_by_text("لا يمكن تحديد ذلك", ["نعم", "كلا"]) is None
    assert t._extract_by_text("الجواب هو 12", ["1", "12"]) == 1
    assert t._extract_by_text("العصر العباسي الأول", ["العصر العباسي", "العصر العباسي الأول"]) == 1


def test_mcq_generate_lists_options():
    """Generate mode asks for a letter, so the options must be in the prompt, also for choice_text tasks."""
    spec = TaskSpec(name="t", hf_id="-", type="mcq", mcq_style="choice_text", fields={"question": "q", "choices": ["a", "b"], "answer": "g", "answer_format": "index0"})
    s = to_samples(spec, [(None, {"q": "سؤال", "a": "الأول", "b": "الثاني", "g": 1})])
    seen = []

    class B:
        spec = ModelSpec(name="m", path="-", type="instruct")
        supports_loglikelihood = True
        def format_prompt(self, p): return p
        def generate(self, prompts, max_new_tokens=0, stop=None): seen.extend(prompts); return ["**ب**"] * len(prompts)
    rec, m = MCQTask(spec, {"letters": "arabic", "mcq_mode": "generate", "mcq_style": "both"}).run(B(), s, [])
    assert "أ. الأول\nب. الثاني" in seen[0] and "أجب بحرف الخيار الصحيح فقط." in seen[0]
    assert m["acc"] == 1.0 and m["unparsed_rate"] == 0.0
    assert MCQTask(spec, {"letters": "arabic", "mcq_style": "both"}).formulations() == ["letter", "cloze"]      # unchanged
    assert MCQTask(spec, {"letters": "arabic"}).formulations() == ["cloze"]


def test_mcq_generate_format_is_part_of_the_cache_key():
    from araslm_eval.runner import Runner
    from araslm_eval.config import load_run_config
    import tempfile
    t, m = TaskSpec(name="t", hf_id="-", type="mcq"), ModelSpec(name="m", path="-", type="instruct", backend="dummy")
    with tempfile.TemporaryDirectory() as d:
        run = lambda mode: Runner([m], [t], {**load_run_config(None), "output_dir": d, "mcq_mode": mode})._settings(m, t)["run"]
        assert "generate_format" in run("generate") and "generate_format" not in run("loglik")


def test_ifeval_checkers():
    assert len(REGISTRY) == 23
    R = REGISTRY
    assert R["punctuation:no_comma"]("نص بلا فواصل") and not R["punctuation:no_comma"]("نص، فيه فاصلة")
    assert R["detectable_format:title"]("<<العنوان>>\nنص")
    assert R["startend:end_checker"]("... هل يمكنني مساعدتك في أي شيء آخر؟", end_phrase="هل يمكنني مساعدتك في أي شيء آخر؟")
    assert R["detectable_format:number_bullet_lists"]("* أ\n* ب\n* ج", num_bullets=3)
    assert R["keywords:frequency"]("ناطحة سحاب و ناطحة سحاب", keyword="ناطحة سحاب", frequency=2, relation="at least")
    assert R["detectable_format:json_format"]('```json\n{"لقب": "الفيحاء"}\n```')
    assert R["detectable_format:tashkeel"]("كتابٍ وقلمٍ وبيتٍ ودارٍ وبابٍ", tashkeel_name="Kasratan", count=5)
    assert R["combination:two_responses"]("أولى\n******\nثانية")
    assert R["keywords:list_existence"]("أنت وأنتما وأنتم", keywords=["أنت", "أنتما", "أنتم"], mode="all")


def test_dummy_end_to_end(tmp_path=None):
    import tempfile
    from araslm_eval.backends.dummy import DummyBackend
    from araslm_eval.report import build_report
    from araslm_eval.runner import Runner
    out = Path(tmp_path or tempfile.mkdtemp())
    spec = TaskSpec(name="toy", hf_id="-", type="mcq", category="Toy",
                    fields={"question": "q", "choices": ["a", "b"], "answer": "ans", "answer_format": "index0"})
    rows = [(None, {"q": f"س{i}", "a": "نعم", "b": "لا", "ans": i % 2}) for i in range(20)]
    samples = to_samples(spec, rows)
    cfg = {"output_dir": str(out), "run_name": "t", "mcq_mode": "loglik", "letters": "arabic"}
    r = Runner([ModelSpec(name="dummy", path="-", backend="dummy")], [spec], cfg, log=lambda *_: None)
    r._data_cache["toy"] = (samples, [])
    import araslm_eval.runner as rm
    rm.load_backend = lambda m: DummyBackend(m)
    run_dir = r.run()
    rep = build_report(run_dir, print_summary=False)
    assert rep["leaderboard"][0]["model"] == "dummy" and len(rep["results"]) >= 1


def test_failed_model_load_not_retried_per_task(tmp_path=None):
    import tempfile
    import araslm_eval.runner as rm
    from araslm_eval.runner import Runner
    out = Path(tmp_path or tempfile.mkdtemp())
    specs = [TaskSpec(name=f"toy{i}", hf_id="-", type="mcq", category="Toy",
                      fields={"question": "q", "choices": ["a", "b"], "answer": "ans", "answer_format": "index0"})
             for i in range(3)]
    samples = to_samples(specs[0], [(None, {"q": "س", "a": "نعم", "b": "لا", "ans": 0})])
    cfg = {"output_dir": str(out), "run_name": "t", "mcq_mode": "loglik", "letters": "arabic"}
    r = Runner([ModelSpec(name="broken", path="-", backend="dummy")], specs, cfg, log=lambda *_: None)
    for s in specs:
        r._data_cache[s.name] = (samples, [])
    calls = []
    rm.load_backend = lambda m: calls.append(m) or (_ for _ in ()).throw(ValueError("needs trust_remote_code"))
    run_dir = r.run()
    assert len(calls) == 1
    errs = [json.loads(p.read_text())["error"] for p in Path(run_dir).glob("raw/broken/*.metrics.json")]
    assert len(errs) == 3 and all("needs trust_remote_code" in e for e in errs), errs


class _CountingBackend:
    """DummyBackend that records batch sizes and can fail on the n-th call (simulates a stopped run)."""
    def __new__(cls, spec, fail_at=None):
        from araslm_eval.backends.dummy import DummyBackend

        class Counting(DummyBackend):
            calls = []

            def loglikelihood(self, requests):
                if len(self.calls) == fail_at:
                    raise RuntimeError("stopped")
                self.calls.append(len(requests))
                return super().loglikelihood(requests)

            def generate(self, prompts, max_new_tokens=256, stop=None):
                self.calls.append(len(prompts))
                return super().generate(prompts, max_new_tokens, stop)
        return Counting(spec)


def test_task_resumes_mid_dataset(tmp_path=None):
    import tempfile
    import araslm_eval.checkpoint as ck
    import araslm_eval.runner as rm
    from araslm_eval.runner import Runner
    out = Path(tmp_path or tempfile.mkdtemp())
    spec = TaskSpec(name="toy", hf_id="-", type="mcq", category="Toy",
                    fields={"question": "q", "choices": ["a", "b"], "answer": "ans", "answer_format": "index0"})
    samples = to_samples(spec, [(None, {"q": f"س{i}", "a": "نعم", "b": "لا", "ans": i % 2}) for i in range(20)])
    old_chunk, ck.CHUNK = ck.CHUNK, 8   # 20 samples x 2 choices = 40 requests = 5 chunks

    def run(name, fail_at=None):
        backends = []
        rm.load_backend = lambda m: backends.append(_CountingBackend(m, fail_at)) or backends[-1]
        cfg = {"output_dir": str(out), "run_name": name, "mcq_mode": "loglik", "letters": "arabic"}
        r = Runner([ModelSpec(name="dummy", path="-", backend="dummy")], [spec], cfg, log=lambda *_: None)
        r._data_cache["toy"] = (samples, [])
        r.run()
        return json.loads((r.out / "raw/dummy/toy.metrics.json").read_text()), backends[0].calls, r.out

    first, calls, run_dir = run("resume", fail_at=2)
    assert first["status"] == "error" and calls == [8, 8]
    second, calls, _ = run("resume")
    assert second["status"] == "ok" and sum(calls) == 24, calls       # only the 24 unsaved requests ran
    assert not (run_dir / "raw/dummy/toy.partial.jsonl").exists()
    clean, _, _ = run("clean")
    assert second["metrics"] == clean["metrics"]
    ck.CHUNK = old_chunk


def test_checkpoint_generate_keys_on_settings(tmp_path=None):
    import tempfile
    from araslm_eval.checkpoint import CheckpointedBackend
    path = Path(tmp_path or tempfile.mkdtemp()) / "t.partial.jsonl"
    inner = _CountingBackend(ModelSpec(name="d", path="-"))
    first = CheckpointedBackend(inner, path, "t").generate(["p1", "p2"], max_new_tokens=5)
    again = CheckpointedBackend(inner, path, "t").generate(["p1", "p2"], max_new_tokens=5)
    assert again == first and inner.calls == [2]                       # reloaded from disk, no model call
    CheckpointedBackend(inner, path, "t").generate(["p1"], max_new_tokens=9)
    assert inner.calls == [2, 1]                                        # different settings -> recomputed


def test_model_selection():
    from araslm_eval.config import select_models
    ms = [ModelSpec(name="a", path="o/a", type="instruct", meta={"set": "core", "edge_total_gt4b": True}),
          ModelSpec(name="b", path="o/b", type="base", meta={"set": "core"}),
          ModelSpec(name="c", path="o/c", type="instruct", meta={"set": "control"})]
    names = lambda xs: [m.name for m in xs]
    assert names(select_models(ms, ["core"])) == ["a", "b"]
    assert names(select_models(ms, "core,control", ["edge_total_gt4b"])) == ["b", "c"]
    assert names(select_models(ms, "all", "base")) == ["a", "c"]


def test_chat_template_kwargs_passed():
    from araslm_eval.backends.base import Backend

    class Tok:
        chat_template = "x"

        def apply_chat_template(self, msgs, tokenize, add_generation_prompt, **kw):
            return f"{msgs[-1]['content']}|{kw}"

    b = Backend(ModelSpec(name="q", path="-", type="instruct", chat_template_kwargs={"enable_thinking": False}))
    b.tokenizer = Tok()
    assert b.format_prompt("hi") == "hi|{'enable_thinking': False}"


def test_chat_prompt_bos_and_suffix():
    """Chat-templated prompts keep the template's own BOS (no second one); raw base prompts get BOS added."""
    from araslm_eval.backends.base import Backend

    class Tok:
        chat_template = "x"
        bos_token_id = 1

        def apply_chat_template(self, msgs, tokenize, add_generation_prompt, **kw):
            return f"<bos>{msgs[-1]['content']}<assistant><think>"

    inst = Backend(ModelSpec(name="i", path="-", type="instruct", prompt_suffix="</think>"))
    base = Backend(ModelSpec(name="b", path="-", type="base", prompt_suffix="</think>"))
    inst.tokenizer = base.tokenizer = Tok()
    assert inst.format_prompt("q") == "<bos>q<assistant><think></think>"
    assert base.format_prompt("q") == "q"                        # suffix only applies to chat prompts
    assert inst.with_bos([1, 5, 6]) == [1, 5, 6] and inst.with_bos([5]) == [5]
    assert base.with_bos([5, 6]) == [1, 5, 6] and base.with_bos([1, 5]) == [1, 5]


def test_chat_format_in_instruct_fingerprint_only():
    """The chat-format version invalidates cached instruct results; base settings (and fingerprints) are unchanged."""
    import tempfile
    from araslm_eval.runner import Runner, CHAT_FORMAT, MODEL_RESULT_KEYS
    spec, _ = _capitals()
    r = Runner([], [spec], {"output_dir": tempfile.mkdtemp(), "run_name": "x"}, log=lambda *_: None)
    base = r._settings(ModelSpec(name="b", path="-", chat_template_kwargs={"enable_thinking": False}), spec)
    inst = r._settings(ModelSpec(name="i", path="-", type="instruct", prompt_suffix="</think>"), spec)
    assert set(base["model"]) == set(MODEL_RESULT_KEYS)
    assert inst["model"]["chat_format"] == CHAT_FORMAT and inst["model"]["prompt_suffix"] == "</think>"


def _capitals(n=6):
    spec = TaskSpec(name="cap", hf_id="-", type="mcq", category="Toy",
                    fields={"question": "q", "choices": ["a", "b", "c"], "answer": "ans", "answer_format": "index0",
                            "cluster": "{src}"})
    rows = [(None, {"q": f"عاصمة {i}", "a": "القاهرة", "b": "دمشق", "c": "بغداد", "ans": i % 3, "src": f"p{i // 2}"})
            for i in range(n)]
    return spec, to_samples(spec, rows)


def test_mcq_both_formulations():
    from araslm_eval.backends.dummy import DummyBackend
    spec, samples = _capitals()
    gold_text = {s.question: s.choices[s.gold] for s in samples}

    class Cloze(DummyBackend):           # knows the answer texts, always picks the first letter
        seen = []

        def loglikelihood(self, requests):
            self.seen += requests
            q = lambda c: next(k for k in gold_text if k in c)
            return [(0.0 if t.strip() == gold_text[q(c)] else -5.0) if len(t.strip()) > 1 else
                    (-0.5 if t.strip() == "أ" else -1.0) for c, t in requests]

    be = Cloze(ModelSpec(name="m", path="-"))
    records, metrics = MCQTask(spec, {"letters": "arabic", "mcq_style": "both"}).run(be, samples, [])
    assert metrics["formulation"] == "cloze" and metrics["acc"] == metrics["acc_norm_cloze"] == 1.0
    assert abs(metrics["acc_letter"] - 1 / 3) < 1e-9 and all(r["acc"] == 1.0 for r in records)
    letter_ctx = next(c for c, t in be.seen if t.strip() == "أ")
    cloze_ctx = next(c for c, t in be.seen if t.strip() == "القاهرة")
    assert "أ. القاهرة" in letter_ctx and cloze_ctx.endswith("الإجابة:") and "القاهرة" not in cloze_ctx
    # task style only: letter scoring, same record keys as before
    records, metrics = MCQTask(spec, {"letters": "arabic"}).run(Cloze(ModelSpec(name="m", path="-")), samples, [])
    assert metrics["formulation"] == "letter" and "acc_letter" not in metrics and set(records[0]) >= {"pred", "acc", "logliks"}
    # options written inside the question -> cloze is impossible, letter only
    spec.fields["choices_in_question"] = True
    assert MCQTask(spec, {"mcq_style": "both"}).formulations() == ["letter"]


def test_cache_reused_only_with_same_settings(tmp_path=None):
    import tempfile
    import araslm_eval.runner as rm
    from araslm_eval.backends.dummy import DummyBackend
    from araslm_eval.runner import Runner
    out = Path(tmp_path or tempfile.mkdtemp())
    spec, samples = _capitals()
    calls, logs = [], []

    def run(**over):
        cfg = {"output_dir": str(out), "run_name": "fp", "mcq_mode": "loglik", "letters": "arabic", **over}
        r = Runner([ModelSpec(name="dummy", path="-", backend="dummy")], [spec], cfg, log=logs.append)
        r._data_cache["cap"] = (samples, [])
        rm.load_backend = lambda m: calls.append(m) or DummyBackend(m)
        r.run()
        return r.out

    run(limit=3)
    run(limit=3)
    assert len(calls) == 1 and any(l.endswith(": cached") for l in logs)
    run_dir = run()                                                     # full run under the same name
    assert len(calls) == 2 and any("run.limit: 3 -> None" in l for l in logs)
    run(mcq_style="both")
    assert len(calls) == 3
    meta = json.loads((run_dir / "raw/dummy/cap.metrics.json").read_text(encoding="utf-8"))
    recs = [json.loads(l) for l in (run_dir / "raw/dummy/cap.samples.jsonl").read_text(encoding="utf-8").splitlines()]
    assert meta["settings"]["run"]["mcq_style"] == "both" and meta["env"]["backend"] == "dummy" and meta["env"]["python"]
    assert [r["cluster"] for r in recs] == ["p0", "p0", "p1", "p1", "p2", "p2"]


def test_rotate_options():
    from araslm_eval.tasks.mcq import rotate
    from araslm_eval.schema import Sample
    s = Sample(id="1", question="q", context="", choices=["a", "b", "c", "d"], gold=1)
    r, k = rotate(s, 1)
    assert k == 1 and r.choices == ["b", "c", "d", "a"] and r.choices[r.gold] == "b"
    r, k = rotate(Sample(id="2", question="q", context="", choices=["a", "b"], gold={0, 1}), 3)
    assert k == 1 and r.gold == {0, 1}
    fixed = Sample(id="3", question="q", context="", choices=["a", "b", "جميع ما سبق"], gold=2)
    assert rotate(fixed, 1) == (fixed, 0)                      # options that point at the others keep their order


def test_repeats_rotate_reuse_and_average(tmp_path=None):
    import tempfile
    import araslm_eval.runner as rm
    from araslm_eval.backends.dummy import DummyBackend
    from araslm_eval.report import build_report
    from araslm_eval.runner import Runner
    out = Path(tmp_path or tempfile.mkdtemp())
    spec, samples = _capitals()
    gen = TaskSpec(name="gen", hf_id="-", type="generate", category="Toy", fields={"question": "q", "gold": "a"})
    gen_samples = to_samples(gen, [(None, {"q": f"س{i}", "a": "42"}) for i in range(4)])
    n_req = []

    class Counting(DummyBackend):
        def loglikelihood(self, requests):
            n_req.append(len(requests))
            return super().loglikelihood(requests)

    def run(**over):
        cfg = {"output_dir": str(out), "run_name": "rep", "mcq_mode": "loglik", "mcq_style": "both",
               "letters": "arabic", **over}
        r = Runner([ModelSpec(name="dummy", path="-", backend="dummy")], [spec, gen], cfg, log=lambda *_: None)
        r._data_cache.update({"cap": (samples, []), "gen": (gen_samples, [])})
        rm.load_backend = lambda m: Counting(m)
        return r.run()

    run_dir = run(repeats=3)
    raw = run_dir / "raw" / "dummy"
    # 6 items x 3 options x 2 formulations in repeat 0; later repeats only re-score the rotated letter prompts
    assert sum(n_req) == 36 + 18 + 18
    assert (raw / "cap.r2.metrics.json").exists() and not (raw / "gen.r1.metrics.json").exists()  # zero-shot generate: once
    assert not list(raw.glob("*.partial.jsonl"))
    r1 = [json.loads(l) for l in (raw / "cap.r1.samples.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["shift"] == 1 for r in r1)
    reps = [json.loads((raw / f).read_text(encoding="utf-8"))["metrics"] for f in
            ("cap.metrics.json", "cap.r1.metrics.json", "cap.r2.metrics.json")]
    assert len({m["acc_norm_cloze"] for m in reps}) == 1     # cloze prompts do not show the options
    rep = build_report(run_dir, print_summary=False)
    row = {(r["task"], r["metric"]): r for r in rep["results"]}
    letter = sum(m["acc_letter"] for m in reps) / 3
    assert abs(row[("cap", "acc_letter")]["value"] - letter) < 1e-9 and row[("cap", "acc")]["n_repeats"] == 3
    assert abs(row[("cap", "acc")]["value"] - max(letter, reps[0]["acc_norm_cloze"])) < 1e-9
    n_req.clear()
    run(repeats=1)                                           # fewer repeats: cached, extra repeat files removed
    assert sum(n_req) == 0 and not (raw / "cap.r1.metrics.json").exists()


def test_base_fewshot_shots():
    from araslm_eval.tasks.generate import GenerateTask
    spec = TaskSpec(name="mt", hf_id="-", type="generate", fields={"question": "q", "gold": "a"}, base_fewshot=2,
                    fewshot_same_group=True, labels={"question": "EN:", "answer": "AR:"})
    rows = [(None, {"q": f"src{i % 4}", "a": f"t{i}", "g": "EG" if i % 2 else "SA"}) for i in range(12)]
    spec.group_by = "g"
    pool = to_samples(spec, rows)
    base, inst = GenerateTask(spec, {}, is_base=True), GenerateTask(spec, {}, is_base=False)
    s = pool[1]
    shots = base.pick_shots(pool, s)
    assert len(shots) == 2 and all(x.group == s.group and x.question != s.question for x in shots)
    assert inst.pick_shots(pool, s) == []
    prompt = base.build_prompt(s, shots)
    assert prompt.count("EN:") == 3 and prompt.endswith("AR:") and "\nEN:" in base.base_stop()


def test_hf_fallback_when_vllm_fails(tmp_path=None):
    import tempfile
    import araslm_eval.runner as rm
    from araslm_eval.backends.dummy import DummyBackend
    from araslm_eval.runner import Runner
    spec, samples = _capitals(2)
    tried = []

    def load(m):
        tried.append(m.backend)
        if m.backend != "hf":
            raise RuntimeError("Engine core initialization failed")
        return DummyBackend(m)

    rm.load_backend, kind = load, rm.resolve_kind
    rm.resolve_kind = lambda m: "hf" if m.backend == "hf" else "vllm"
    try:
        cfg = {"output_dir": str(Path(tmp_path or tempfile.mkdtemp())), "run_name": "fb", "mcq_mode": "loglik"}
        r = Runner([ModelSpec(name="m", path="-", backend="auto")], [spec], cfg, log=lambda *_: None)
        r._data_cache["cap"] = (samples, [])
        out = r.run()
    finally:
        rm.resolve_kind = kind
    assert tried == ["auto", "hf"]
    assert json.loads((out / "raw/m/cap.metrics.json").read_text(encoding="utf-8"))["status"] == "ok"


def test_leaderboard_grouped_by_category(tmp_path=None):
    import csv
    import tempfile
    import araslm_eval.runner as rm
    from araslm_eval.backends.dummy import DummyBackend
    from araslm_eval.report import build_report
    from araslm_eval.runner import Runner
    out = Path(tmp_path or tempfile.mkdtemp())
    mcq, samples = _capitals()
    mcq.category = "Knowledge"
    gen = TaskSpec(name="gen", hf_id="-", type="generate", category="Instruction & generation",
                   fields={"question": "q", "gold": "a"}, base_fewshot=1, fewshot_split="train", metrics=["em"])
    gs = to_samples(gen, [(None, {"q": f"س{i}", "a": "42"}) for i in range(4)])
    models = [ModelSpec(name="b", path="-", backend="dummy"), ModelSpec(name="i", path="-", type="instruct", backend="dummy")]
    r = Runner(models, [mcq, gen], {"output_dir": str(out), "run_name": "lb", "mcq_mode": "loglik"}, log=lambda *_: None)
    r._data_cache.update({"cap": (samples, []), "gen": (gs, gs)})
    rm.load_backend = lambda m: DummyBackend(m)
    run_dir = r.run()
    build_report(run_dir, print_summary=False)
    head = list(csv.reader((run_dir / "leaderboard.csv").read_text(encoding="utf-8-sig").splitlines()))[:2]
    assert head[0][head[1].index("cap")] == "Knowledge" and head[0][head[1].index("gen")] == "Instruction & generation"
    assert head[0].index("Knowledge") < head[0].index("Instruction & generation")
    meta = json.loads((run_dir / "raw/b/gen.metrics.json").read_text(encoding="utf-8"))
    assert meta["num_fewshot"] == 1 and meta["fewshot_base_only"]
    try:
        from openpyxl import load_workbook
    except ImportError:
        return
    ws = load_workbook(run_dir / "leaderboard.xlsx").active
    col = [c.value for c in ws[2]].index("gen") + 1
    fills = {ws.cell(row=r_, column=1).value: ws.cell(row=r_, column=col).fill.start_color.rgb for r_ in (3, 4)}
    assert fills["b"].endswith("F8CBAD") and not fills["i"].endswith("F8CBAD")


def test_registry_full_suite():
    from araslm_eval.config import load_tasks, select_tasks
    tasks = load_tasks(Path(__file__).resolve().parent.parent / "configs" / "tasks.yaml")
    full = select_tasks(tasks, ["full"])
    cats = {t.category for t in full}
    assert len(full) == 20 and all(t.enabled for t in full)
    assert cats == {"Knowledge", "Culture & dialects", "Linguistic competence", "Reasoning",
                    "Instruction & generation", "Trust & safety"}


def _run_dir(scores, clusters=None, task="t", out=None):
    """A fake run: scores = {model: [0/1 per item]}."""
    import tempfile
    out = Path(out or tempfile.mkdtemp())
    for m, xs in scores.items():
        d = out / "raw" / m
        d.mkdir(parents=True, exist_ok=True)
        recs = [{"id": f"q{i}", "group": "", "acc": float(x), "cluster": (clusters or {}).get(i, "")} for i, x in enumerate(xs)]
        mean = sum(xs) / len(xs)
        (d / f"{task}.metrics.json").write_text(json.dumps(
            {"model": m, "model_path": m, "model_type": "base", "model_meta": {}, "task": task, "task_type": "mcq",
             "category": "Knowledge", "primary_metric": "acc", "status": "ok", "n": len(xs), "repeat": 0,
             "metrics": {"acc": mean, "acc_stderr": 0.0}, "env": {}}), encoding="utf-8")
        (d / f"{task}.samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return out


def test_intervals_paired_and_ranked():
    import csv
    from araslm_eval.stats import write_intervals
    base = [i % 2 for i in range(200)]
    better = [1 if i % 10 == 0 else x for i, x in enumerate(base)]       # right wherever `base` is, plus 20 items
    run = _run_dir({"base": base, "better": better, "copy": base})
    t = write_intervals(run, n_boot=400, workers=1).set_index("model")
    assert abs(t.at["base", "score"] - 50) < 1e-6 and abs(t.at["better", "score"] - 60) < 1e-6
    assert t.at["base", "ci_lo"] < 50 < t.at["base", "ci_hi"]
    assert (t.at["better", "rank_lo"], t.at["better", "rank_hi"]) == (1, 1)
    pairs = {(r["model_a"], r["model_b"]): r for r in csv.DictReader((run / "pairwise.csv").open(encoding="utf-8-sig"))}
    assert pairs[("better", "base")]["significant"] == "True"            # the unpaired intervals overlap
    assert t.at["better", "ci_lo"] < t.at["base", "ci_hi"]
    same = pairs.get(("base", "copy")) or pairs[("copy", "base")]
    assert same["significant"] == "False" and float(same["ci_hi"]) == 0.0


def test_clustered_items_are_resampled_together():
    import numpy as np
    from araslm_eval.stats import resampling_weights
    cl = ["a"] * 5 + ["b"] * 5 + ["", ""]
    w = resampling_weights(cl, 300, np.random.default_rng(0))
    assert (w[:5] == w[0]).all() and (w[5:10] == w[5]).all()             # one cluster, one count
    assert (w[10] != w[11]).any()                                        # items without a cluster are independent
    from araslm_eval.stats import write_intervals
    xs = ([1] * 10 + [0] * 10) * 10
    width = lambda c: (lambda t: float(t.ci_hi.iloc[0] - t.ci_lo.iloc[0]))(write_intervals(_run_dir({"m": xs}, c), n_boot=400, workers=1))
    assert width({i: f"p{i // 10}" for i in range(200)}) > 2 * width(None)


def test_chrf_statistics_match_sacrebleu():
    import sacrebleu
    from araslm_eval.stats import chrf_from_statistics, chrf_statistics
    hyp = ["ذهب الولد إلى المدرسة", "", "الجو جميل اليوم في الرياض", "English output"]
    ref = ["ذهب الطفل إلى المدرسة صباحا", "نص مرجعي", "الجو جميل اليوم", "مخرجات عربية"]
    st = chrf_statistics(hyp, ref)
    assert abs(float(chrf_from_statistics(st.sum(0))) - sacrebleu.corpus_chrf(hyp, [ref], word_order=2).score) < 1e-9


def test_excluded_items_leave_every_score():
    from araslm_eval.config import load_exclusions, load_tasks
    from araslm_eval.report import build_report
    run = _run_dir({"a": [1, 1, 0, 0], "b": [0, 1, 0, 1]})
    rep = build_report(run, print_summary=False, n_boot=50, exclude={"t": {"q2", "q3"}})
    acc = {r["model"]: (r["value"], r["n"]) for r in rep["results"] if r["is_primary"]}
    assert acc == {"a": (1.0, 2), "b": (0.5, 2)} and rep["excluded_items"] == {"t": 2}
    assert {r["model"]: r["score"] for r in rep["intervals"]} == {"a": 100.0, "b": 50.0}
    reg = Path(__file__).resolve().parent.parent / "configs" / "tasks.yaml"
    assert {t: len(v) for t, v in load_exclusions(reg).items()} == {"arabicmmlu_verified": 1415}
    # exclusion is applied when scores are aggregated: it must not invalidate cached answers
    from araslm_eval.runner import Runner
    import dataclasses, tempfile
    spec = next(t for t in load_tasks(reg) if t.name == "arabicmmlu_verified")
    r = Runner([], [], {"output_dir": tempfile.mkdtemp(), "run_name": "x"}, log=lambda *_: None)
    m = ModelSpec(name="m", path="-")
    assert r._settings(m, spec) == r._settings(m, dataclasses.replace(spec, exclude_items=None))


def test_rescore_cuts_invented_examples():
    import tempfile
    from araslm_eval.rescore import rescore_run
    out = Path(tempfile.mkdtemp())
    for model, typ in (("inst", "instruct"), ("base", "base")):
        d = out / "raw" / model
        d.mkdir(parents=True)
        recs = [{"id": "1", "output": "#### 18\n\nالسؤال: كم؟\nالإجابة: #### 7", "gold": "#### 18", "numeric_em": 0.0},
                {"id": "2", "output": "الناتج 5", "gold": "#### 5", "numeric_em": 1.0}]
        (d / "gsm.samples.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
        (d / "gsm.metrics.json").write_text(json.dumps({
            "model": model, "model_type": typ, "task": "gsm", "task_type": "generate", "status": "ok", "num_fewshot": 5,
            "primary_metric": "numeric_em", "metrics": {"numeric_em": 0.5, "numeric_em_stderr": 0.5},
            "settings": {"task": {"name": "gsm", "hf_id": "-", "type": "generate", "metrics": ["numeric_em"]}}}), encoding="utf-8")
    assert rescore_run(out, log=lambda *_: None) == 1                    # base models already stopped while decoding
    m = json.loads((out / "raw/inst/gsm.metrics.json").read_text(encoding="utf-8"))
    r = json.loads((out / "raw/inst/gsm.samples.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert m["metrics"]["numeric_em"] == 1.0 and m["metrics_before_rescore"]["numeric_em"] == 0.5
    assert r["output"] == "#### 18" and r["output_full"].endswith("#### 7")
    assert rescore_run(out, log=lambda *_: None) == 0                    # running it again changes nothing


def test_fewshot_instruct_models_stop_at_next_example():
    from araslm_eval.tasks.generate import GenerateTask
    seen = {}
    class B:
        class spec: is_instruct = True
        def format_prompt(self, p): return p
        def generate(self, prompts, max_new_tokens=0, stop=None): seen["stop"] = stop; return ["5"] * len(prompts)
    gen = TaskSpec(name="g", hf_id="-", type="generate", fields={"question": "q", "gold": "a"}, metrics=["em"], fewshot_split="train")
    s = to_samples(gen, [(None, {"q": f"س{i}", "a": "5"}) for i in range(3)])
    GenerateTask(gen, {}).run(B(), s, s)
    assert seen["stop"] is None                                          # zero-shot: free-form answer
    gen.num_fewshot = 1
    GenerateTask(gen, {}).run(B(), s, s)
    assert any("السؤال:" in x for x in seen["stop"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
