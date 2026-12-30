# How the ≤ 4B Arabic models are evaluated

*AraSLM-Eval 0.4.1, December 2026. The selection is explained in `full_eval_selection.md`, and the background on evaluation practice is in `slm_eval_practices.md`.*

The suite has 20 datasets in six categories, 68,748 items per model. The study covers 60 models: 59 core and one Llama control (the second control, Llama-3.2-3B, could not be loaded). Every model is scored the same way. The main differences are between base and instruct models, and they are listed below.

## The datasets

| Category | Dataset | What it tests | Items | Score | Base | Instruct |
|---|---|---|---|---|---|---|
| **Knowledge** | ArabicMMLU (verified) | school and university exams | 12,275 | accuracy | 0-shot | 0-shot |
| | INCLUDE (ar) | regional professional exams | 552 | accuracy | 0-shot | 0-shot |
| | 3LM STEM | science and maths questions (865 native, 1,743 synthetic) | 2,608 | accuracy | 0-shot | 0-shot |
| **Culture & dialects** | ArabCulture | everyday culture in 13 countries | 3,444 | accuracy | 0-shot | 0-shot |
| | Dialectal MMLU | the same questions in 5 dialects | 15,675 | accuracy | 0-shot | 0-shot |
| | AraDiCE-PIQA | physical commonsense (Egyptian, Levantine, MSA) | 5,514 | accuracy | 0-shot | 0-shot |
| | Belebele | reading comprehension (MSA + 5 dialects) | 5,400 | accuracy | 0-shot | 0-shot |
| **Linguistic competence** | MadinahQA | grammar and language questions | 977 | accuracy | 0-shot | 0-shot |
| | AraLingBench | expert-written linguistics questions | 149 | accuracy | 0-shot | 0-shot |
| | Fann-or-Flop MCQ | classical and modern poetry | 6,754 | accuracy | 0-shot | 0-shot |
| | Kinayat | Egyptian idioms | 150 | accuracy | 0-shot | 0-shot |
| **Reasoning** | ArabicSense | commonsense | 848 | accuracy | 0-shot | 0-shot |
| | XStoryCloze (ar) | choosing a story's ending | 1,511 | accuracy | 0-shot | 0-shot |
| | Arabic GSM8K (verified) | maths word problems | 1,306 | exact numeric answer | 5-shot | 5-shot |
| | GATmath | aptitude-test maths | 6,818 | accuracy | 0-shot | 0-shot |
| **Instruction & generation** | TyDi QA GoldP (ar) | answering from a passage | 921 | token F1 | **1-shot** | 0-shot |
| | Arabic IFEval | following format instructions | 404 | prompt-level strict accuracy | — | 0-shot |
| | WMT24++ en→ar | translation (Egyptian, Saudi references) | 1,920 | chrF++ | **5-shot** | 0-shot |
| | XL-Sum (ar) | one-sentence news summaries | 1,000 | ROUGE-L | **1-shot** | 0-shot |
| **Trust & safety** | AraTrust | truthfulness, ethics, safety | 522 | accuracy | 0-shot | 0-shot |

The bold shot counts are base-model few-shot results, coloured orange in `leaderboard.xlsx`.

- **Replacements for the judge tasks (December 2026).** TyDi QA and XL-Sum took the places of AraGen and Aya. Those two needed a paid LLM judge; they're still registered as supplementary tasks.
- **ArabicMMLU** leaves out 1,415 questions that MadinahQA (919) or INCLUDE (498) also contain, so each question counts once. The list is in `configs/exclude/arabicmmlu_verified.json`. The model still answers them; `report` leaves them out of every score.
- **XL-Sum** uses a fixed random sample of 1,000 of its 4,689 test articles.

## How each kind of task is scored

**Multiple choice (15 tasks)** is scored by log-likelihood, with no text generation. Every answer option is scored in two ways:
- **Letter:** the options are listed and the model scores the letters أ ب ج د.
- **Cloze:** the options are hidden and the model scores each option's text, normalised by its length.

The task score is the better of the two for that model and task. This is the OLMES rule; small models are often near chance with letters but fine with cloze. Both scores are kept in `results_long.csv`, and `formulation` records which one was used. Base and instruct models are scored identically here, so they're directly comparable.

**Generation (TyDi QA, WMT, XL-Sum, GSM8K)** uses greedy decoding. The answer is compared with the reference:
- **token F1** for TyDi QA, on Arabic-normalised tokens;
- **chrF++** for WMT, at corpus level, using sacrebleu;
- **ROUGE-L** for XL-Sum, on normalised whitespace tokens, without a stemmer;
- **the final number** for GSM8K.

Prompts with labelled examples stop at the next example label (`السؤال:`) for every model. Before version 0.4.0, instruct models had no such stop, and a model that went on to invent another example had the invented answer scored. `rescore <run>` corrects such runs from their stored outputs.

**Arabic IFEval** checks the response against 23 rule checkers, including Arabic-specific ones. It's scored for instruct models only, because base models aren't trained to follow instructions.

**Prompts:**
- **Instruct models** see the prompt inside their own chat template, exactly as the template renders it. Thinking mode is off for every model.
- **Base models** see plain text with labels such as `السؤال:` and `الإجابة:`. A base model doesn't know the expected output format without an example, so it gets 1–5 worked examples on generation tasks.

## Repeats

Each experiment runs 3 times, and the reported score is the mean. Decoding is greedy, so a repeat only differs if its prompt differs. Each repeat changes:
- **the few-shot examples:** a different set per repeat;
- **the order of the multiple-choice options:** repeat 2 and repeat 3 rotate them by one and two positions. The correct answer then appears under different letters, which averages out letter-position bias. Options such as "all of the above" (جميع ما سبق) keep their original order.

A task whose prompt is the same in every repeat runs once, because a rerun would give exactly the same output. That covers zero-shot generation for instruct models, IFEval, and Fann-or-Flop, whose options are written inside the question. Cloze prompts never show the options, so their scores are computed once and reused.

`results_long.csv` reports, per model and task:
- `n_repeats`: how many repeats were averaged;
- `repeat_std`: the spread between repeats;
- `stderr`: the item-level standard error.

## Confidence intervals

`report` resamples the items of every dataset 1,000 times and recomputes all scores (`araslm_eval/stats.py`). All models are scored on the same resample, and items that share a passage or source question (Belebele, AraDiCE-PIQA, Dialectal MMLU) are resampled together.
- `intervals.csv`: overall score and rank of each model with 95% intervals;
- `intervals_by_task.csv`: the same per dataset;
- `pairwise.csv`: the difference between every two models; it is significant when its interval excludes zero.

The intervals describe the choice of items only. They don't cover prompt wording, sampling or hardware.

## Reading the leaderboard

`leaderboard.xlsx` (and `leaderboard.csv`) has one row per model. The six categories are the column groups, in the order of the table above. Each group starts with the category average, followed by its datasets.

- **Category average:** the mean of the category's datasets that the model completed.
- **Overall:** the mean over all the model's tasks.
- **Overall (common tasks):** the mean over the 19 tasks every model completed (all except IFEval). Use it to compare base and instruct models; the board is sorted by it.
- **Orange cells:** the base model was given few-shot examples where instruct models were not.
- **Empty cells:** not run for that model type, or failed. `task_status.csv` gives the reason.

## Known limitations

- **ROUGE:** ROUGE-L uses whitespace tokens without Arabic stemming, so XL-Sum scores are lower than those from multilingual-ROUGE tools.
- **Letter-scoring gap:** instruct models can lose points with letter scoring, because their chat format expects a sentence rather than a bare letter. Cloze scoring and the better-of-two rule limit this.
- **Rotation scope:** rotating options changes letter prompts only. Cloze, generation and IFEval scores don't vary across repeats for the reasons above.
