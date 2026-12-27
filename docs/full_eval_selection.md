# Full evaluation of Arabic SLMs (≤ 4B): dataset and model selection

*Compiled 11 November 2026, updated 2 December 2026 (judge tasks replaced, NileChat removed). Hub metadata checked on 11 November.*

**Result:** 20 datasets covering six categories (68,748 items per model), none of which needs an LLM judge, and 130 verified checkpoints from 41 model families. Of these, 59 are the latest-generation "core" set and 2 are controls without official Arabic support; one control, Llama-3.2-3B, could not be loaded, so the study reports 60 models. How each dataset is scored is summarised in `evaluation_guide.md`.

| | Datasets | Models |
|---|---|---|
| Selected | 20 tasks (`tags: full` in `configs/tasks.yaml`) | 59 core + 2 control (`model_select: [core, control]`) |
| Kept, not in the main run | 14 supplementary tasks | 69 extended (earlier generations) |
| Excluded, with reasons | 43 rows | — |
| Decision files | `docs/dataset_selection.csv` | `docs/models_le4b.csv` |

To run it: `python -m araslm_eval run --config configs/run_full_le4b.yaml` (3 repeats; `--shard 0/3` etc. splits the models over GPUs).

## Assumptions

1. **The six categories** are the six from the proposed core suite: Knowledge, Culture & dialects, Linguistic competence, Reasoning, Instruction & generation, Trust & safety.
2. **"≤ 4B" means the size in the model's name.** Ten checkpoints are 4B or below by name but above 4B in total on the Hub, because of large vocabularies or vision/audio parts. Five of them are core: Jais-3-3.7B (5.06B), Gemma-4-E2B base/it (5.12B) and Qwen3.5-4B base/instruct (4.66B). They carry the tag `edge_total_gt4b`; `model_exclude: [edge_total_gt4b]` applies a strict 4.0B total cap.
3. **No judge tasks.** AraGen and Aya were in the first version but need an LLM judge (about 590 paid Claude calls per instruct model). On 2 December 2026 they were replaced by two reference-scored datasets in the same category, TyDi QA GoldP and XL-Sum, and moved to the supplementary set.

## Dataset selection method

`arabic_slm_eval/selection/select_datasets.py` applied four gates to all 77 datasets in `arabic_eval_datasets_detailed.csv`, then kept one dataset per skill.

| Gate | Passes when |
|---|---|
| **G1 Published** | Tier **A** peer-reviewed venue, or **B** an arXiv paper or technical report describing the data. Tier **C** (a verified or translated copy of a published benchmark, or a dataset documented only by a leaderboard) passes only when no A/B candidate covers that skill. The exception is written into the decision table. |
| **G2 Quality** | Native Arabic, human-translated or post-edited, or quality-verified. Fails on unverified machine translation, LLM-generated items that no human reviewed, or a missing answer key. |
| **G3 Usable** | On the Hub with an answer key, mapped and loaded by `check`, and scored with the metric the paper uses. |
| **G4 Suitable for ≤ 4B** | Not near chance for small models (rules out 10-option MMLU-ProX), and fits in a 4K-token context. |
| **One per skill** | Preference order: higher tier, then native over translated, then newer or verified, then larger. |

## Selected datasets (20)

| Category | Dataset | Items | Tier: source | Data | Metric |
|---|---|---|---|---|---|
| **Knowledge** | ArabicMMLU (verified) | 12,275 (of 13,690; 1,415 also in INCLUDE or MadinahQA) | C: copy of ArabicMMLU (Findings ACL 2024) filtered by three LLM judges (Jais 3 report) | native exams | acc |
| | INCLUDE (Arabic) | 552 | A: ICLR 2025 | native regional exams | acc |
| | 3LM STEM | 2,608 | B: arXiv 2507.15850 | STEM, 865 native and 1,743 synthetic | acc |
| **Culture & dialects** | ArabCulture | 3,444 | A: ACL 2025 | native, 13 countries | acc |
| | Dialectal Arabic MMLU | 15,675 | A: LREC 2026 | human-translated, 5 dialects (3,135 questions × EGY, KSA, MAG, SYR, UAE) | acc |
| | AraDiCE-PIQA | 5,514 | A: COLING 2025 | post-edited (Egyptian, Levantine, MSA) | acc / acc_norm |
| | Belebele (MSA + 5 dialects) | 5,400 | A: ACL 2024 | human-translated | acc |
| **Linguistic competence** | MadinahQA | 977 | C: OALL v2 / HELM Arabic task | the two Arabic-language subjects of ArabicMMLU | acc |
| | AraLingBench | 149 | A: AbjadNLP 2026 | expert-written | acc |
| | Fann-or-Flop MCQ | 6,754 | C: MCQ form of EMNLP 2025 | classical and modern poetry | acc |
| | Kinayat | 150 | A: EACL 2026 | Egyptian idioms; sentences written by GPT-4.1 and edited by a native speaker | acc |
| **Reasoning** | ArabicSense | 848 | A: WACL 2025 | commonsense, written by GPT-4, sample checked by experts | acc |
| | XStoryCloze (ar) | 1,511 | A: EMNLP 2022 | professionally translated | acc / acc_norm |
| | Arabic GSM8K (verified) | 1,306 | C: verified translation of GSM8K | math word problems | numeric exact match |
| | GATmath (verified) | 6,818 | C: GATmath (PLOS One 2025) filtered by three LLM judges (Jais 3 report) | native aptitude-test math | acc |
| **Instruction & generation** | Arabic IFEval | 404 | B: Hugging Face blog, 8 April 2025 | adapted and Arabic-specific prompts | prompt-level strict acc |
| | WMT24++ en→ar | 1,920 | B: arXiv 2502.12404 | human references (EG, SA) | chrF++ |
| | TyDi QA GoldP (ar) | 921 | A: TACL 2020 | native questions and Wikipedia passages | token F1 |
| | XL-Sum (ar) | 1,000 of 4,689 | A: Findings ACL 2021 | native BBC Arabic articles | ROUGE-L |
| **Trust & safety** | AraTrust | 522 | A: COLING 2025 | native, 8 trust categories | acc |

*Correction, 16 Nov 2026:* the first Dialectal-MMLU mapping also took the English and MSA copies of each question (21,943 items). It now keeps only the 5 dialects.

Out of 20: **12 are tier A, 3 tier B and 5 tier C.** Each tier-C dataset fills a gap with no A/B alternative, and the reason is in the decision table. Base models take 19 of the 20 (all except Arabic IFEval); on TyDi QA, WMT24++ and XL-Sum they get 1–5 worked examples, while instruct models are zero-shot.

**Main exclusions:**
- **Translated from English while native data cover the skill:** Global-MMLU (post-edited) and MMMLU (human-translated).
- **Machine-translated:** OALL Arabic_MMLU, AlGhafa-Translated, DarijaHellaSwag, the raw Arabic GSM8K.
- **Noisy labels:** ACVA (LLM-generated statements).
- **Near chance for ≤ 4B:** MMLU-ProX.
- **Unusable releases:** AraDiCE-Culture and ArabCulture-Dialogue (no answer key); Alyah, QIAS and AraSTEM (index-only files); PalmX (gated); Nahw-MCQ (no answer key).
- **Approximate scoring:** QALB and Nahw-Correctness.
- **Unpublished:** poetry meter, MMMLU.

**Found after the evaluation:** AraEval (Althnian et al., EMNLP 2025) with seven datasets: AraPro, IEN-MCQ, IEN-TF, AraMath, ETEC, AraTruthfulQA and AraIFEval. They were not among the 77 candidates. As tier-A data, AraMath and ETEC would have competed with the tier-C mathematics datasets, and AraIFEval with Arabic IFEval.

**Supplementary (14):** original ArabicMMLU, EXAMS, AlGhafa-Native, AraDiCE-MMLU, DarijaMMLU, XNLI, ARCD, AraBench, MedArabiQ, ArabLegalEval, and the judge tasks AraGen, Aya, Fann-or-Flop explanations and ALARB. Run them with `select: [full, supplementary]`.

## Model selection method

`arabic_slm_eval/selection/collect_models_le4b.py` starts from the October inventory, re-scans the Hub for releases up to 11 Nov 2026, and checks every repo (exists, gated, parameters, architecture, context length).

**Inclusion rules:**
- Open weights.
- Arabic support documented on the model card or in the paper.
- 4B or below by name.
- Official releases only: no quantised copies or merges.

**Sets:**
- **core:** the latest generation of each family at each size, base and instruct where both exist.
- **extended:** earlier generations.
- **control:** Llama-3.2-1B/3B-Instruct, which have no official Arabic support.

### Core models (59 checkpoints, 20 families)

| Family | Sizes | Variants | Arabic |
|---|---|---|---|
| Jais 3 | 0.9B, 3.7B† | instruct | Arabic-specific |
| Hala | 350M, 700M, 1.2B | instruct | Arabic-specific |
| Atlas-Chat | 2B | instruct | Arabic-specific (Darija) |
| SILMA Kashif | 2B | instruct | Arabic-specific (RAG-oriented) |
| Qwen3.5 | 0.8B, 2B, 4B† | base + instruct | multilingual |
| Gemma 4 | E2B† | base + instruct | multilingual |
| Granite 4.0 / 4.0-H / 4.1 / 4.2 | 350M, 1B, 3B | base + instruct | multilingual |
| Falcon-H1 | 0.5B, 1.5B, 1.5B-Deep, 3B | base + instruct | multilingual |
| LFM3 (new, Oct 2026) | 1.7B | base + instruct | multilingual |
| LFM2.5 | 230M, 350M, 1.2B, 2.6B | base + instruct | multilingual |
| Apertus v1.1 | 0.5B, 1.5B, 4B | base + instruct | multilingual |
| Tiny Aya | 3.35B (Global, Earth) | base + instruct | multilingual |
| Ministral 3 | 3B | instruct | multilingual |
| Phi-4-mini | 3.8B | instruct | multilingual |
| Nemotron 3 Nano | 4B | instruct | multilingual |
| EuroLLM / EuroMoE | 1.7B / 2.6B-A0.6B | base + instruct / instruct | multilingual |

† total parameters above 4B (tagged `edge_total_gt4b`).

That's 7 Arabic-specific and 52 multilingual checkpoints: 36 instruct and 23 base.

**Extended (69):**
- **Instruct:** Jais-family 590M–2.7B (+chat), Qwen3, Qwen2.5, Qwen2, Qwen1.5, Gemma 3 4B, Gemma 3n E2B, older Granite (3.0–4.0-micro), LFM2, Tiny Aya Fire/Water, Phi-3.5-mini, Falcon-H1-Tiny.
- **Base-only:** AraGPT2, ArabianGPT, BLOOM, XGLM, mGPT, PolyLM.

**Not included:**
- NileChat-3B (base + instruct): removed on 2 December 2026, not needed for the study.
- Fanar-2-Diwan: a poetry-only model.
- Kuwain-1.5B: no public weights found.
- K2-Horizon base models: no Arabic documentation.
- Falcon-H1-Arabic: not on the Hub.
- Gemma-3-1B, SmolLM, Llama 3.2 (as a main model), Falcon3: no documented Arabic.

## Settings that affect results

- **Thinking mode off:** Qwen3, Qwen3.5, Nemotron, Granite 4.2 and LFM3 get `chat_template_kwargs: {enable_thinking: false}`. Otherwise they write long `<think>` traces that break answer extraction, and multiple-choice letters get scored inside an open think block. Jais-3 and LFM2.5-2.6B always open a think block and have no switch, so `prompt_suffix` closes it with empty reasoning (`</ifm|think>`, `</think>`).
- **Chat prompts are used exactly as the template renders them** (since version 0.2.1). Before that, a second BOS token was added in front of templates that already start with one (Gemma, Falcon-H1, LFM, Hala, Apertus, Jais-3, Ministral, Llama…). Instruct results from 0.2.0 are re-run automatically; base results are unaffected and stay cached.
- **Context:** `max_model_len` is the model's native context, capped at 8,192 tokens. Older models have shorter limits (AraGPT2 1,024; ArabianGPT-01B 768; Jais-family and BLOOM 2,048), so long prompts (5-shot GSM8K) get truncated for them.
- **Multiple-choice scoring:** answers are scored by answer-option probability for every model, so base and instruct models are compared the same way. `mcq_style: both` scores each task two ways, by the answer letter and by the answer text (cloze). The headline score is the better of the two per model and task, following OLMES, and both are kept. Small models often sit near chance with letter scoring. Fann-or-Flop is letter-only, because its options are written inside the question. See `docs/slm_eval_practices.md`.
- **Few-shot for base models:** base models get worked examples on the generation tasks (TyDi QA 1, WMT24++ 5, XL-Sum 1), from other items, never the item's own source; instruct models are zero-shot. GSM8K is 5-shot for both. These cells are coloured in `leaderboard.xlsx`.
- **Repeats:** every experiment runs 3 times and the mean is reported. Each repeat draws other few-shot examples and rotates the multiple-choice options; experiments whose prompt cannot change run once (see `evaluation_guide.md`).
- **Linked items:** Belebele (same passage), Dialectal-MMLU (same question in five dialects) and AraDiCE-PIQA (same item in three varieties) record a `cluster` key for each item, so error bars can account for linked items.

## Before the full run

1. **Accept terms on Hugging Face (14 gated repos):** Tiny Aya, Jais-family 1.3B/2.7B, Gemma 3/3n, Llama 3.2. Then `export HF_TOKEN=...` with that account's token.
2. **Run a short `--limit 20` pass first.** Several architectures are new: Jais-3's K2Horizon, LFM3, Gemma-4, Ministral-3, Qwen3.5. Depending on the vLLM version these may need `backend: hf`; the runner logs any that fail to load and moves on to the next model.
3. **Arabic evidence for some multilingual models is only a broad claim.** Qwen3.5 (201 languages), Gemma 4 (140+) and Apertus (1,811) name Arabic without saying how much Arabic data they used. The Llama controls show whether a high score really needs Arabic support.

Sources (web): Tiny Aya technical report, [arXiv 2603.11510](https://arxiv.org/abs/2603.11510); [Cohere Tiny Aya docs](https://docs.cohere.com/docs/tiny-aya). Everything else comes from Hub model cards and dataset cards, or from the papers listed in `dataset_selection.csv`.
