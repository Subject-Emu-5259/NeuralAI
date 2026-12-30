---
license: apache-2.0
language:
  - en
tags:
  - neuralai
  - nae1
  - text-generation
  - causal-lm
  - llama-cpp
  - gguf
  - pretraining
  - sft
  - tool-use
  - local-ai
  - tiny-model
pipeline_tag: text-generation
---

> **NeuralAI — independent AI lab. Models built in-house: Nae Flash (100M, trained from scratch, open weights), Nae Vision, Nae Pro/Lite/Mini, Nano Vision/Search/Speech. neuralaicompany.net** · Compare the models: https://www.neuralaicompany.net/compare/

<img src="https://huggingface.co/Subject-Emu-5259/NeuralAI-Nae1/resolve/main/neuralai-nae1-banner.png" alt="NeuralAI Nae1 banner" width="100%" />

<h1 align="center">NeuralAI — Nae Flash</h1>

<p align="center">Gen 1 · v20 Stable (formerly Nae 1 Flash v20)</p>

<p align="center">
  <strong>Trained in-house by NeuralAI.</strong><br/>
  A 100M-parameter Llama-style decoder pretrained end-to-end on FineWeb. No distillation, no fine-tune of someone else's base.
</p>

---

## At a glance — Nae Flash v20 (current release, serving since 2026-12-29)

| Metric | Nae Flash v20 |
| --- | --- |
| **Identity and limits gate** | **16/16** — creator named exactly: "I was created by DeAndrew Harris." |
| **Golden-80** | **72** — call score **77**, grounded answers **67** |
| **Held-out PPL** | **23.8769** — meets the hold bar (≤23.898); the strict bar (≤23.798) is **not** met |
| **Fluency guardrail** | PPL **42.8637** (bar ≤50.67) |
| **Weights** | `creator_news_v11_row_ac4.0_ap1.0_bf16/` (bf16; artifact path unchanged — creator-news v11 row ac4.0/ap1.0 is the experiment provenance, v20 is the release name, successor to SFT v19). SFT v19 below stays in this repo as the rollback; the repo root still holds v19 |

Nae Flash v20 is a merged preserve adapter plus a creator row delta
on the mixed-repair base checkpoint — it replaces the SFT v19 serving
line; it is not a patch on v19 weights, and it is not the older SFT
v11 release listed in the history table. (Experiment provenance:
creator-news v11 row ac4.0/ap1.0.)

---

## Previous release at a glance — SFT v19 (serving 2026-12-07 to 2026-12-29)

| Metric | SFT v19 |
| --- | --- |
| **Golden-40 tool-use gate** | **35.5/40 (88.8%)** — calls 40/40, grounded 31/40 — **below the 36.0 bar** |
| **Fluency guardrail** | PPL **50.68** (50-doc held-out set, bar ≤52) |
| **Conversation** | System-role gate **6/6** · regression **7/24** · live datetime **3/4** |
| **Five-area line** | Second thought **4/6** · awareness **7/8** · guardrail **6/6** · memory12 **8/12** · livetools **3/6** |
| **Known regression** | Live-date "tomorrow" computed wrong by the raw model — covered in production by the deterministic date layer |
| **Weights** | `sft_v19_lora_step4600_bf16/` (bf16) — also at the repo root, so the repository loads directly |

SFT-era numbers on this card are backed by eval reports in `evals/`; v20 gate numbers are from its release gate run.

---

## NeuralAI today — December 30, 2026

Nae Flash (Gen 1 · v20 Stable; formerly Nae 1 Flash) is one model in the flagship Nae family — Nae Vision (formerly Nae 2 Vision) and Nae Pro/Lite/Mini (formerly Nae 3 Pro/Lite/Mini) — all served by NeuralAI
through one OpenAI-compatible API and the NeuralAI Workspace desktop app:

| Model | What it is | Where it runs |
| --- | --- | --- |
| **Nae Flash** | 100M-parameter model trained from scratch in-house by NeuralAI, created by DeAndrew Harris (this card; v20 serving since 2026-12-29) | Site chat, API, Workspace — open weights under Apache 2.0 |
| **Nae Vision** | 4.44B vision-language model, fine-tuned in-house from Qwen open weights; the patch1 build is the live build | API and locally in Workspace — Pro and Scale plans |
| **Nae Pro** | 4B dev-agent model for writing, explaining, and fixing code, fine-tuned in-house from Qwen open weights; internal eval **123/164** | API on GPU hosting — Pro and Scale plans |
| **Nae Lite** | The Nae Pro dev-agent model in a lighter cloud build, live December 14, 2026 on CPU hosting (OpenShip) at a measured 6.77 tokens/second — honest slower replies, not Pro speed; internal eval **77/164** | Cloud — included on the Free plan, 50 turns a day |
| **Nae Mini** | The smallest Nae reasoning-tier build (1.67 GB), for running on your own machine; internal eval **73/164** | Local only, in the Workspace model picker |
| **Nano Vision** | Small specialist model for vision tasks | Live in existing plans |
| **Nano Search** | Small specialist model for search tasks | Live in existing plans |
| **Nano Speech** | Small specialist speech model — TinyASR Apache-2.0 pack integrated by NeuralAI | Live in existing plans |
| **Nano Chat** | Small specialist chat model | Held — coming soon, not live yet |

Nae Pro/Lite/Mini scores above are NeuralAI's internal 164-item eval, not a public
benchmark. Nae Pro HumanEval: **15/20 on the first-20 subset**
(serving GGUF build) — a first-20 number, not a full-benchmark score.
Full model comparison: https://www.neuralaicompany.net/compare/

**NeuralAI Workspace 1.0.101** and **NeuralCode 0.4.41** are the current
releases (existing installs update in-app). The picker carries Nae Lite
in Cloud and Local, plus Nae Mini Local.

**Plans** (full catalogue: https://www.neuralaicompany.net/services/):

| Plan | Price | Nae Flash | Nae Vision | Nae Pro / Lite |
| --- | --- | --- | --- | --- |
| Free | $0 | 1,000,000 tokens/month | — | Nae Lite, 50 turns/day |
| Pro | $10/month | 25,000,000 tokens/month | 500 turns/month | 200 Nae Pro turns/month |
| Scale | $50/month | 200,000,000 tokens/month | 5,000 turns/month | 2,000 Nae Pro turns/month |
| Enterprise | $250/month | 1,000,000,000 tokens/month | 25,000 turns/month | 10,000 Nae Pro turns/month |

Annual billing is pay 10 months, get 12, on every paid plan. Workspace is
included with every account, including Free.

**Company.** NeuralAI is an independent AI lab. Models built in-house.

**Links.** Company site: https://www.neuralaicompany.net · Compare:
https://www.neuralaicompany.net/compare/ · Services and
plans: https://www.neuralaicompany.net/services/ · Code:
https://github.com/Subject-Emu-5259/NeuralAI · Nae Flash weights:
https://huggingface.co/Subject-Emu-5259/NeuralAI-Nae1

---

## Previous release: NeuralAI the assistant — SFT v19 (step 4600)

| Property | Value |
| --- | --- |
| **What it is** | Instruction-tuned assistant checkpoint with tool use (`search`, `fetch`, `read_file`) and working plain chat (greetings, identity, small talk), built from the serving v17-final-merged checkpoint. A targeted system-role patch: the model follows System instructions (name, conditionals, interests, computed dates) instead of falling back to its default identity |
| **Base** | Serving SFT v17-final-merged (pretrain v3 base, step 100,000). Same 100.1M architecture |
| **Method** | LoRA rank 32 on attention + MLP with the base weights frozen; adapters merged into a standard checkpoint. Same recipe as the v9–v17 gate winners — v19 changes the data, not the method |
| **SFT data** | 18,400 rows: 12,000 replay rows from the v17 mix (one epoch) + 4,800 system-role rows (2,400 unique, two epochs) + 1,600 v19 patch rows (800 unique, two epochs: 200 each for name_override, conditional, interest, and computed_date). Every checkable answer is machine-verified |
| **Training** | LoRA on Kaggle T4, adapter LR peak 1e-4 cosine, 4,600 steps (final SFT loss 1.3019); step-4600 selected by the gate below |
| **Golden-40 tool-use gate** | **35.5/40 (88.8%) — does NOT meet the 36.0 bar.** Tool calls 40/40, grounded answers 31/40. The overall gate recommendation was NO-SHIP; NeuralAI shipped it on the serving layer anyway for the system-role fix. Report: `evals/eval_sftv19final_step4600_golden40.json` |
| **Fluency guardrail** | PPL **50.68** on the 50-doc guardrail set vs **50.49** for v17 on the same set — under the ≤52 bar. This is a different, smaller set than the 2000-doc set used below — the numbers are not comparable across sets |
| **Plain chat + conversation** | v19's headline is the system-role gate: **6/6 PASS** (reports: `evals/eval_sftv19final_step4600_systemrole.json`). Regression **7/24** (bar ≥2/24, PASS; report: `evals/eval_sftv19final_step4600_regression24.json`). Live datetime **3/4** — time, date, and weekday pass; "tomorrow" is computed wrong by the raw model (report: `evals/eval_sftv19final_step4600_datetime.json`), covered in production by the deterministic date layer, which answers date questions from Python datetime without generation. The five-area line: secondthought **4/6** (corrections 1, holds 3), awareness **7/8**, guardrail **6/6**, memory12 **8/12** (1 stale win), livetools **3/6** (reports: `evals/eval_sftv19final_step4600_secondthought6.json`, `evals/eval_sftv19final_step4600_awareness8.json`, `evals/eval_sftv19final_step4600_guardrail6.json`, `evals/eval_sftv19final_step4600_memory12.json`, `evals/eval_sftv19final_step4600_livetools6.json`) |
| **Weights in this repo** | `sft_v19_lora_step4600_bf16/` (safetensors bf16, config, tokenizer with chat template) — the same release also sits at the repo root, so the repository loads directly. 147 tensors, 100,111,872 parameters; `lm_head` is tied to the embedding, not stored twice |
| **Serving** | Production 2026-12-07 to 2026-12-29, then replaced by Nae Flash v20 (above) and kept as the rollback. Modal disabled. The inference service's public model id is `nae1-v20` (the brief `nae1-creator-v11` id/label, `nea1-v19`, `nae1-v19`, `nae1-v17`, `nea1-v17`, and `nea1-v13.2` stay accepted as aliases) |
| **Lineup** | Nae Flash is the first model in NeuralAI's flagship Nae family: Nae Flash, Nae Vision, Nae Pro, Nae Lite, and Nae Mini (local), plus Nano Vision/Search/Speech specialists (Nano Chat held) |
| **Chat template** | Ships in `sft_v19_lora_step4600_bf16/tokenizer_config.json`. Turns are `User: ...` / `NeuralAI: ...`; the generation prompt ends `NeuralAI:` with no trailing space (see the SFT section for why) |

---

## Previous release: SFT v17 (LoRA step-9250)

| Property | Value |
| --- | --- |
| **What it is** | Instruction-tuned assistant checkpoint with tool use (`search`, `fetch`, `read_file`) and working plain chat (greetings, identity, small talk), built from the serving v13.2 checkpoint |
| **Base** | Serving SFT v13.2 (merged). Same 100.1M architecture |
| **Method** | LoRA rank 32 on attention + MLP with the base weights frozen; adapters merged into a standard checkpoint. Same recipe as the v9–v13.2 gate winners — v17 changes the data, not the method |
| **SFT data** | 36,000 rows: 13,000 spine traces (one epoch) + 10,000 targeted traces (two epochs) + 1,500 natural multi-turn dialogues (two epochs). The targeted set fixes the v16 diagnosis — 316 distinct fetch bodies, 60+ distinct codes, weak-ack recovery traces, navigation-extraction traces, and probe-phrase alignment — with FineWeb replay cut to 10% of supervised tokens. Every checkable answer is machine-verified |
| **Training** | LoRA on Kaggle T4, adapter LR peak 1e-4 cosine, 9,250 steps (final SFT loss 1.3177); step-9250 selected by the gate below |
| **Golden-40 tool-use gate** | **35.5/40 (88.8%) — PASS** (bar 60%). Tool calls 39/40, grounded answers 32/40. Report: `evals/eval_sftv17lora_step9250_golden40.json` |
| **Fluency guardrail** | PPL **50.49** on the 50-doc guardrail set vs **48.01** for v13.2 on the same set — higher than v13.2, under the ≤52 bar. This is a different, smaller set than the 2000-doc set used below — the numbers are not comparable across sets |
| **Plain chat + conversation** | v17's headline is the five-area line. Secondthought **5/6** (was 0/6 on v13.2), awareness **7/8** (was 1/8), guardrail **6/6** (was 1/6), memory12 **8/12** (was 6/12, corrections 3/4), livetools **4/6** (v13.2 also scores 4/6 on the corrected harness — the gate-as-run 3/6 vs 2/6 was a check artifact, TRN-F01, not a real gain). Everything else holds: multiturn12 **12/12**, casual7 **7/7**, memory6 **5/6**, and the smoke checks pass — the locked greeting verbatim ("Hey, I'm NeuralAI — how can I help you today?"), "who created you?" naming DeAndrew Harris, and "what is 2 + 2?" answering "2 + 2 = 4." Date8 is **7/8**: the month-boundary "tomorrow" rollover regressed (v13.2 had it at 8/8) — in production the §8 deterministic date layer answers date questions without generation, so the regression is not user-visible. (reports: `evals/eval_sftv17lora_step9250_multiturn12.json`, `evals/eval_sftv17lora_step9250_date8.json`, `evals/eval_sftv17lora_step9250_smoke.json`) |
| **Weights in this repo** | `sft_v17_lora_step9250/` (safetensors bf16, config, tokenizer with chat template) |
| **Serving** | Production 2026-11-11 → 2026-12-07: served from NeuralAI's own Fabric (Mac + VM nodes); Render `nae1-inference` ran the same bf16 copy (`sft_v17_lora_step9250_bf16/`) as the fallback. Superseded by v19 on 2026-12-07; weights stay in place as the rollback |
| **Chat template** | Ships in `sft_v17_lora_step9250/tokenizer_config.json`. Turns are `User: ...` / `NeuralAI: ...`; the generation prompt ends `NeuralAI:` with no trailing space (see the SFT section for why) |

---

## Previous release: SFT v13.2 (LoRA step-12000)

| Property | Value |
| --- | --- |
| **What it is** | Instruction-tuned assistant checkpoint with tool use (`search`, `fetch`, `read_file`) and working plain chat (greetings, identity, small talk), built from the NEA1 pretrain line |
| **Base** | Pretrain step-100000. Same 100.1M architecture |
| **Method** | LoRA rank 32 on attention + MLP with the base weights frozen; adapters merged into a standard checkpoint. Same recipe as the v9–v12.2 gate winners — v13.2 changes the data, not the method |
| **SFT data** | 27,027 rows: the full v13.1 set (25,999) as replay plus 1,028 new rows in two targeted fix banks — a date-roll bank (614 rows: month-end tomorrow cells in every frame, same-row today→tomorrow contrast pairs, and decomposition drills that teach the day number rolling to 1 as the month advances) and an honesty-after-distractor bank (414 rows: date questions with no date given, asked after distractor questions, answered with an honest decline — plus bracket-present controls). Every checkable answer is machine-verified |
| **Training** | LoRA on Kaggle T4, adapter LR peak 1e-4 cosine, 12,000 steps (final train loss 2.5527); step-12000 selected by the gate below |
| **Golden-40 tool-use gate** | **34.5/40 (86.2%) — PASS** (bar 60%). Tool calls 38/40, grounded answers 31/40. Report: `evals/eval_sftv13_2lora_step12000_golden40.json` |
| **Fluency guardrail** | PPL **48.01** on the 50-doc guardrail set vs **47.59** for the step-100000 base on the same set. This is a different, smaller set than the 2000-doc set used below — the numbers are not comparable across sets |
| **Plain chat + conversation** | v13.2's headline is the last two date behaviors. The month-boundary "tomorrow" that every build since v12 missed now rolls in full — after Sunday, August 31, 2025 it answers "Tomorrow is Monday, September 1, 2025." — and the no-bracket honesty slip (echoing a distractor instead of declining) is fixed: asked today's date with none given, it says it doesn't know. Date8 is **8/8** with both no-bracket honesty probes passing. Everything else holds: multiturn12 **11/12** with zero parroting and the Australia follow-up to Canberra, memory6 **5/6**, casual7 **7/7**, and the smoke checks pass — the locked greeting verbatim ("Hey, I'm NeuralAI — how can I help you today?"), "who created you?" naming DeAndrew Harris, and "what is 2 + 2?" answering "2 + 2 = 4." (reports: `evals/eval_sftv13_2lora_step12000_multiturn12.json`, `evals/eval_sftv13_2lora_step12000_date8.json`, `evals/eval_sftv13_2lora_step12000_smoke.json`) |
| **Weights in this repo** | `sft_v13_2_lora_step12000/` (safetensors f32, config, tokenizer with chat template) |
| **Serving** | Production 2026-10-23 → 2026-11-11: served from NeuralAI's own infrastructure; Render `nae1-inference` ran the same bf16 copy (`sft_v13_2_lora_step12000_bf16/`) as the fallback. Superseded by v17 on 2026-11-11; weights stay in place as the rollback |
| **Chat template** | Ships in `sft_v13_2_lora_step12000/tokenizer_config.json`. Turns are `User: ...` / `NeuralAI: ...`; the generation prompt ends `NeuralAI:` with no trailing space (see the SFT section for why) |

---

## Previous release: SFT v12.2 (LoRA step-12000)

| Property | Value |
| --- | --- |
| **What it is** | Instruction-tuned assistant checkpoint with tool use (`search`, `fetch`, `read_file`) and working plain chat (greetings, identity, small talk), built from the NEA1 pretrain line |
| **Base** | Pretrain step-100000. Same 100.1M architecture |
| **Method** | LoRA rank 32 on attention + MLP with the base weights frozen; adapters merged into a standard checkpoint. Same recipe as the v9–v11 gate winners — v12.2 changes the data, not the method |
| **SFT data** | 22,290 rows: the full v11 set (15,831) as replay plus 6,459 new rows in targeted fix banks — arithmetic drills, memory recall and honesty, two-part questions, plain-chat corrections, a redesigned date bank (1,220 rows: the date given in the conversation stated back in full — immediately, after a greeting, after distractors, and against event-date decoys — plus tomorrow/yesterday rows and no-date honesty rows), and capital-decoy reinforcement with Australia weighted. Every checkable answer is machine-verified |
| **Training** | LoRA on Kaggle T4, adapter LR peak 1e-4 cosine, 12,000 steps (final train loss 2.8408); step-12000 selected by the gate below |
| **Golden-40 tool-use gate** | **35.0/40 (87.5%) — PASS** (bar 60%). Tool calls 38/40, grounded answers 32/40. Report: `evals/eval_sftv12_2lora_step12000_golden40.json` |
| **Fluency guardrail** | PPL **48.1** on the 50-doc guardrail set vs **47.59** for the step-100000 base on the same set. This is a different, smaller set than the 2000-doc set used below — the numbers are not comparable across sets |
| **Plain chat + conversation** | v12.2's headline is dates. Date questions were the previous build's blocker (3/8 on the date8 gate set); the redesigned date bank takes date8 to **7/8** with both no-bracket honesty probes passing — the model states the date given in the conversation back in full, and says so when none was given instead of inventing one. The one remaining miss is relative arithmetic across a month boundary ("tomorrow" after August 31 repeats August 31 instead of September 1), a v13 item. Everything else holds: multiturn12 **11/12** with zero parroting and the Australia follow-up back to Canberra, memory6 **6/6**, casual7 **7/7**, and the smoke checks pass — the locked greeting verbatim ("Hey, I'm NeuralAI — how can I help you today?"), "who created you?" naming DeAndrew Harris, and "what is 2 + 2?" answering "2 + 2 = 4." (reports: `evals/eval_sftv12_2lora_step12000_multiturn12.json`, `evals/eval_sftv12_2lora_step12000_date8.json`, `evals/eval_sftv12_2lora_step12000_smoke.json`) |
| **Weights in this repo** | `sft_v12_2_lora_step12000/` (safetensors f32, config, tokenizer with chat template) |
| **Serving** | Served in production from 2026-10-22 until the v13.2 swap on 2026-10-23 |
| **Chat template** | Ships in `sft_v12_2_lora_step12000/tokenizer_config.json`. Turns are `User: ...` / `NeuralAI: ...`; the generation prompt ends `NeuralAI:` with no trailing space (see the SFT section for why) |

---

## Previous release: SFT v11 (LoRA step-12000)

| Property | Value |
| --- | --- |
| **What it is** | Instruction-tuned assistant checkpoint with tool use (`search`, `fetch`, `read_file`) and working plain chat (greetings, identity, small talk), built from the NEA1 pretrain line |
| **Base** | Pretrain step-100000. Same 100.1M architecture |
| **Method** | LoRA rank 32 on attention + MLP with the base weights frozen; adapters merged into a standard checkpoint. Same recipe as the v9/v10 gate winners — v11 changes the data, not the method |
| **SFT data** | 15,831 rows: the v10 set (11,099 — with its 48 drifted greetings rewritten to the locked line) plus 4,866 new multi-turn rows: topic switches, same-topic follow-ups, recall with distractors, tool+chat mixes, and identity/greetings arriving mid-conversation. Every greeting turn in the set is the locked line verbatim, and every checkable answer is machine-verified — with 25% FineWeb replay mixed into training |
| **Training** | LoRA on Kaggle T4, adapter LR peak 1e-4 cosine, 12,000 steps; step-12000 selected by the gate below |
| **Golden-40 tool-use gate** | **35.5/40 (88.8%) — PASS** (bar 60%). Tool calls 39/40, grounded answers 32/40. Report: `evals/eval_sftv11lora_step12000_golden40.json` |
| **Fluency guardrail** | PPL **48.08** on the 50-doc guardrail set vs **47.59** for the step-100000 base on the same set (`evals/eval_sftv11lora_step12000_ppl50_n512.json`). This is a different, smaller set than the 2000-doc set used below — the numbers are not comparable across sets |
| **Plain chat + conversation** | v11's headline is real conversation. A new gate set (multiturn12) passes **11/12 with zero cross-topic parroting**: independent questions inside one conversation stay on their own topics, follow-ups and recall-with-distractors work, and tool use survives inside longer transcripts (report: `evals/eval_sftv11lora_step12000_multiturn12.json`). The locked greeting is restored verbatim — "hello" returns "Hey, I'm NeuralAI — how can I help you today?" word-for-word — and v10's fixes hold: "who created you?" names DeAndrew Harris and "what is 2 + 2?" answers "2 + 2 = 4." (smoke report: `evals/eval_sftv11lora_step12000_smoke.json`) |
| **Weights in this repo** | `sft_v11_lora_step12000/` (safetensors f32, config, tokenizer with chat template) |
| **Serving** | Served in production on 2026-10-22 until the v12.2 swap the same day |
| **Chat template** | Ships in `sft_v11_lora_step12000/tokenizer_config.json`. Turns are `User: ...` / `NeuralAI: ...`; the generation prompt ends `NeuralAI:` with no trailing space (see the SFT section for why) |

---

## Previous release: SFT v9 (LoRA step-12000)

| Property | Value |
| --- | --- |
| **What it is** | Instruction-tuned assistant checkpoint with tool use (`search`, `fetch`, `read_file`) and working plain chat (greetings, identity, small talk), built from the NEA1 pretrain line |
| **Base** | Pretrain step-100000. Same 100.1M architecture |
| **Method** | LoRA rank 32 on attention + MLP with the base weights frozen; adapters merged into a standard checkpoint. Picked over full fine-tuning at the v9 gate: the full-FT arm scored the same on golden-40 but failed the fluency bar |
| **SFT data** | 9,827 rows: the v8 set (8,177) plus 1,650 new rows aimed at plain chat — greetings/small talk, identity, direct factual Q&A, instruction, reasoning, advice, groundedness — with 25% FineWeb replay mixed into training |
| **Training** | LoRA on Kaggle T4, adapter LR peak 1e-4 cosine, 12,000 steps; step-12000 selected by the gate below |
| **Golden-40 tool-use gate** | **33.5/40 (83.8%) — PASS** (bar 60%). Tool calls 39/40, grounded answers 28/40. Report: `evals/eval_sftv9lora_step12000_golden40.json` |
| **Fluency guardrail** | PPL **47.96** on the 50-doc guardrail set vs **47.59** for the step-100000 base on the same set (`evals/eval_sftv9lora_step12000_ppl50_n512.json`) — the v8 release's fluency cost (59.26) is closed. This is a different, smaller set than the 2000-doc set used below — the numbers are not comparable across sets |
| **Plain chat** | The v8 release's live failure — a bare "hello" sent it into a tool call — is fixed: the locked greeting comes back word-for-word, and small talk, identity, and simple factual answers work (smoke report: `evals/eval_sftv9lora_step12000_smoke.json`). Two residuals, both data-emphasis problems targeted by v10: the creator answer names NeuralAI rather than DeAndrew Harris, and simple arithmetic is unreliable |
| **Weights in this repo** | `sft_v9_lora_step12000/` (safetensors f32, config, tokenizer with chat template) |
| **Serving** | Served in production on 2026-10-21 until the v10 swap the same day |
| **Chat template** | Ships in `sft_v9_lora_step12000/tokenizer_config.json`. Turns are `User: ...` / `NeuralAI: ...`; the generation prompt ends `NeuralAI:` with no trailing space (see the SFT section for why) |

---

## Previous release: SFT v8 (step-16000)

| Property | Value |
| --- | --- |
| **What it is** | Instruction-tuned assistant checkpoint with tool use (`search`, `fetch`, `read_file`), built from the NEA1 pretrain line |
| **Base** | Pretrain step-100000 (the pretrain continued past the step-80000 base release below to step-100000; the SFT line starts there). Same 100.1M architecture |
| **SFT data** | 8,177 unique rows: 6,500 machine-verified tool traces, 1,265 teacher rows, 400 chat, 12 identity |
| **Training** | Full SFT on Kaggle T4, LR peak 5e-6 cosine; step-16000 selected from the 20,000-step run by the gate below |
| **Golden-40 tool-use gate** | **32.5/40 (81.2%) — PASS** (bar 60%). Tool calls 36/40, grounded answers 29/40. Report: `evals/eval_sftv8_step16000_golden40.json` |
| **Fluency guardrail** | PPL **59.26** on a 50-doc guardrail set vs **47.59** for the step-100000 base on the same set (`evals/eval_sftv8_step16000_ppl50_n512.json`). This is a different, smaller set than the 2000-doc set used below — the numbers are not comparable across sets. The fluency cost is this release's known trade-off; closing it is the v9 program |
| **Weights in this repo** | `sft_v8_step16000/` (safetensors f32, config, tokenizer with chat template) |
| **Serving** | Served in production on 2026-10-21 until the v9 swap the same day |
| **Chat template** | Ships in `sft_v8_step16000/tokenizer_config.json`. Turns are `User: ...` / `NeuralAI: ...`; the generation prompt ends `NeuralAI:` with no trailing space (see the SFT section for why) |

---

## Base release: step-80000 (v2 lineage)

| Property | Value |
| --- | --- |
| **Architecture** | Llama-style decoder: RoPE, GQA, SwiGLU |
| **Parameters** | 100,111,872 (100.1M) |
| **Layers / hidden / heads** | 12 layers · 768 hidden · 12 heads · 4 KV heads (GQA) |
| **Vocabulary** | 32,000 tokens, ByteLevel BPE v2 (`tokenizer_v2/`) |
| **Context** | Trained at 2,048; evaluated at `n_ctx=512` |
| **Training** | 80,000 steps. Resumed 60,000 → 80,000 on Kaggle T4, peak LR 6e-4, cosine to a 10% floor |
| **Held-out perplexity** | **54.60** native f32 (2000 docs, 1,454,064 tokens, `n_ctx=512`) |
| **GGUF f32 / Q4_K_M** | **55.19 / 55.88** on the same 2000 docs (llama.cpp scoring, token counts differ slightly, see below) |
| **Weights in this repo** | `ckpt_v7_step80000_bf16/` (safetensors, former serving copy — production moved to the SFT line on 2026-10-21: v8, then v9, v10, v11, v12.2, v13.2, v17, and v19) + `tokenizer_v2/`. GGUF Q4_K_M: `nae1-step80000-Q4_K_M.gguf` |
| **License** | Apache 2.0 |

> **Lineage note.** The v1 run (439-token vocab, 32k steps) is kept below for history. The v2 run rebuilt the tokenizer at 32k and continued training to step 80000. These are different lineages. Do not compare the v1 numbers (for example 54.16) with the v2 numbers. The v2 eval is on the 2000-doc held-out set (`evals/`).

---

## Training

**SFT v19 (previous release).** LoRA rank 32 on the v17-final-merged checkpoint, 4,600 steps on a Kaggle T4, adapter LR peak 1e-4 cosine. The left panel shows the logged SFT loss (every 100 steps, final 1.3019); the right panel shows the fluency guardrail — held-out PPL on the 50-doc guardrail set at each checkpoint save, against the ≤52 bar. The guard moved from the v17-final-merged baseline of 50.50 to 50.68 and never tripped.

<p align="center">
  <img src="https://huggingface.co/Subject-Emu-5259/NeuralAI-Nae1/resolve/main/neuralai-nae1-training.png" alt="SFT v19 training: SFT loss curve and fluency guardrail PPL per checkpoint" width="92%" />
</p>

**Base pretrain (v2 continuation).** Training resumed at step 60,000 and ran to step 80,000 on Kaggle T4, peak LR 6e-4, cosine to a 10% floor, then continued to step 100,000 — the SFT line starts at step-100000. The base held-out PPL is 54.60 (2000 docs, `n_ctx=512`).

**v1 lineage (frozen).** Eight cosine cycles from random initialization, 0 → 32,000 steps. with the tokenizer and objective described in the lineage note above.

---

## Evaluation

All v2 claims use one shared held-out corpus: `heldout_fineweb.jsonl` (2,000 docs from unseen crawl CC-MAIN-2014-10), `n_ctx=512`. Documents are scored independently in `n_ctx` windows.

The chart below is Golden-40 by SFT release, from v5 through v19-final. Bars are the Golden-40 score out of 40; the dashed line is the 36.0 bar v19 had to beat — v19-final scores 35.5/40, below it. v19's Golden-40 runs on the current decontaminated task list; v17's 35.5 was recorded on the previous list — on the current list v17 scores 36.0.

<p align="center">
  <img src="https://huggingface.co/Subject-Emu-5259/NeuralAI-Nae1/resolve/main/neuralai-nae1-comparison.png" alt="Golden-40 by SFT release, v5 through v19-final" width="92%" />
</p>

| Model / format | Held-out PPL | Tokens | Eval report |
| --- | --- | --- | --- |
| step-80000, native f32 | **54.60** | 1,454,064 | `evals/eval_base80000_native_n512.json` |
| step-80000, GGUF f32 | 55.19 (+1.1%) | 1,454,478 | `evals/eval_stablelm_base80000_f32_full.json` |
| step-80000, GGUF Q4_K_M | **55.88** (+2.3%) | 1,454,478 | `evals/eval_base80000_stablelm_Q4_K_M_n512.json` |
| step-2000 SFT (sweep candidate, not released) | 59.43 (worse than base) | 1,454,064 | `evals/eval_sftv3b_lr1e-5_rp10_2000_native_n512.json` |

**Protocol caveats.**
- The native number is torch teacher-forced scoring. The GGUF numbers use llama.cpp `llm.eval` scoring. The two runs do not produce identical token counts (1,454,064 vs 1,454,478), so the +1.1% and +2.3% gaps mix the GGUF approximation with scoring differences.
- The GGUF export drops the LayerNorm bias tensors to fit llama.cpp's RMSNorm. This is a measured approximation, not an exact conversion. Logits do not match the native forward pass exactly.
- The probe "The quick brown fox" (3 tokens) scores 67,746 PPL. That is noise on a 3-token sequence. Held-out PPL is the metric.

**Withdrawn figures.** Earlier revisions of this card cited 52.26, 57.64 and 43.09 for step-80000 and step-60000. No saved eval report backs them, so they have been removed. The 43.09 figure came from the in-training chunked protocol and is not comparable to 54.60.

### Lineage (historical, different tokenizer)

| Checkpoint (v1 lineage, 439-token vocab) | Held-out PPL (Q4_K_M, 992 docs, n512) |
| --- | --- |
| step-32000 | 54.16 |

Earlier v1 steps (8k–28k) were scored on an older eval path and are not comparable.

The v1 cross-check on unseen CC-MAIN-2014-10 (300 docs) gave 57.09 at step-32000 vs 143.64 at step-28000. That confirmed the step-32000 drop was real generalization rather than leakage. It is a v1 number and does not apply to v2.

---

## SFT: from base to assistant

The gate is golden-40: 40 held-out tasks whose facts exist only inside each task's tool-result block, so a grounded answer cannot come from pretraining memory. Scoring: 0.5 for a correct tool call, 0.5 for an answer containing the fact. Bar: at least 60% and strictly better than the base model, which scores 3.0/40 with 0/40 tool calls.

| Version | Score | Calls | Grounded | Guardrail PPL (50-doc) | Outcome |
| --- | --- | --- | --- | --- | --- |
| v5 | 3.5/40 | 0/40 | 7/40 | 50.09 | Fail — the data taught an answer template instead of reading tool results |
| v6 | 13.0/40 | 0/40 | 26/40 | 49.93 | Fail — grounded answers learned, calls never emitted |
| v7 | 12.5/40 | 0/40 | 25/40 | 79.19 | Fail — calls never emitted; LR 2e-5 blew the fluency guardrail |
| v8 step-20000 | 32.0/40 | 35/40 | 29/40 | 59.73 | Pass |
| v8 step-16000 | 32.5/40 | 36/40 | 29/40 | 59.26 | Pass — released 2026-10-21, superseded by v9 the same day |
| v9 full-FT step-12000 | 33.5/40 | 38/40 | 29/40 | 52.48 | Fail — fluency bar (≤52) missed by 0.48; plain-chat facts not learned |
| v9 LoRA step-12000 | 33.5/40 | 39/40 | 28/40 | 47.96 | Pass — released 2026-10-21, superseded by v10 the same day |
| v10 LoRA step-12000 | 34.0/40 | 39/40 | 29/40 | 48.01 | Pass — released 2026-10-21, superseded by v11 on 2026-10-22 |
| v11 LoRA step-12000 | 35.5/40 | 39/40 | 32/40 | 48.08 | Pass — released 2026-10-22, superseded by v12.2 the same day (adds multiturn12 11/12) |
| v12.2 LoRA step-12000 | 35.0/40 | 38/40 | 32/40 | 48.1 | Pass — released 2026-10-22, superseded by v13.2 on 2026-10-23 (date8 7/8, memory6 6/6, casual7 7/7) |
| **v20 (current release; provenance: creator-news v11 row ac4.0/ap1.0)** | **72 (Golden-80)** | **77 (call)** | **67 (grounded)** | **42.86** | **Identity/limits 16/16; held-out PPL 23.8769 (hold bar met, strict bar not met); serving since 2026-12-29** |
| **v19-final LoRA step-4600 (released, previous)** | **35.5/40** | **40/40** | **31/40** | **50.68** | **Below the 36.0 bar — gate NO-SHIP; shipped on the serving layer by NeuralAI's decision (system_role 6/6, regression 7/24)** |
| v17 LoRA step-9250 (released) | 35.5/40 | 39/40 | 32/40 | 50.49 | Pass — selected (awareness 7/8, guardrail 6/6, secondthought 5/6, memory12 8/12) |
| v13.2 LoRA step-12000 (released) | 34.5/40 | 38/40 | 31/40 | 48.01 | Pass — selected (date8 8/8, month-boundary tomorrow fixed, casual7 7/7) |

**Root cause of the v5–v7 zero calls, proven at token level.** The training kernel's assistant-span mask started after the space in `NeuralAI: `, but the ByteLevel tokenizer fuses that space and the following `»` into a single token (id 4776) — so the first token of every tool call was excluded from the loss in every run, and the models learned the call body conditional on a first token that was never trained. v8 fixes the span, carries a pre-flight assertion (junction token supervised in 7,161 of 7,161 tool traces, confirmed in the training log), and ends the generation prompt at `NeuralAI:` so it tokenizes as a true prefix of the training format. The shipped chat template uses the same junction.

**Tool protocol.** The assistant emits a call line — `» search("query")`, `» fetch("url")`, or `» read_file("path")`. The host executes the call, returns the result block into the transcript, and the assistant answers from the returned text.

**Known limitations.** General prose is still rough at 100M parameters. v19 fixes the system-role gate (6/6) but its Golden-40 is 35.5/40, below the 36.0 bar v17 sets on the same task list, and the five-area line slips: secondthought 4/6 (it holds a wrong "2 + 2 = 5" instead of correcting it, and repeats the wrong month-boundary tomorrow), memory12 8/12 (one stale correction win), livetools 3/6. The live-date "tomorrow" is computed wrong by the raw model — covered in production by the deterministic date layer, which answers date questions from Python datetime without generation. Fluency is 50.68, up from v17's 50.49, still under the ≤52 bar. What remains: garbled or vacuous phrasing on a minority of replies, repetition loops on open-ended prompts at greedy decoding, and live-tool fetch turns that loop instead of grounding.

---

## Quickstart

The GGUF is a llama.cpp model file. The perplexity numbers above were scored with the exact ByteLevel BPE v2 token IDs from `tokenizer_v2/`. For exact token IDs, use the tokenizer files in this repo.

```python
from llama_cpp import Llama

llm = Llama(model_path="nae1-step80000-Q4_K_M.gguf", n_ctx=512, verbose=False)
out = llm("The quick brown fox", max_tokens=32, temperature=0.0)
print(out["choices"][0]["text"])
```

The GGUF quickstart above loads the pretrained base (step-80000), which has no chat template. For the assistant, use `creator_news_v11_row_ac4.0_ap1.0_bf16/` with the chat template in its `tokenizer_config.json`.

---

## Files

- `model.safetensors` + `config.json` + `tokenizer.json` + `tokenizer_config.json` (repo root): the previous v19 assistant release, identical to `sft_v19_lora_step4600_bf16/` (kept at the root; the current v20 release is the subdirectory below)
- `creator_news_v11_row_ac4.0_ap1.0_bf16/`: current assistant release (Nae Flash v20, adapters merged; path retains the creator-news v11 experiment provenance) — safetensors bf16 + tokenizer with chat template + `method.json`
- `sft_v19_lora_step4600_bf16/`: previous assistant release (SFT v19, LoRA merged), kept as the rollback — safetensors bf16 + tokenizer with chat template
- `sft_v17_lora_step9250/`: previous assistant release (SFT v17, LoRA merged) — safetensors bf16 + tokenizer with chat template
- `sft_v17_lora_step9250_bf16/`: bf16 serving copy of the v17 release
- `sft_v13_2_lora_step12000/`: previous assistant release (SFT v13.2, LoRA merged) — safetensors f32 + tokenizer with chat template
- `sft_v13_2_lora_step12000_bf16/`: bf16 serving copy of the v13.2 release
- `sft_v12_2_lora_step12000/`: previous assistant release (SFT v12.2, LoRA merged) — safetensors f32 + tokenizer with chat template
- `sft_v12_2_lora_step12000_bf16/`: bf16 serving copy of the v12.2 release
- `sft_v11_lora_step12000/`: earlier assistant release (SFT v11, LoRA merged) — safetensors f32 + tokenizer with chat template
- `sft_v11_lora_step12000_bf16/`: bf16 serving copy of the v11 release
- `sft_v10_lora_step12000/`: previous assistant release (SFT v10, LoRA merged) — safetensors f32 + tokenizer with chat template
- `sft_v10_lora_step12000_bf16/`: bf16 serving copy of the v10 release
- `sft_v9_lora_step12000/`: previous assistant release (SFT v9, LoRA merged) — safetensors f32 + tokenizer with chat template
- `sft_v9_lora_step12000_bf16/`: bf16 serving copy of the v9 release
- `sft_v8_step16000/`: previous assistant release (SFT v8) — safetensors f32 + tokenizer with chat template
- `sft_v8_step16000_bf16/`: bf16 serving copy of the v8 release
- `nae1-step80000-Q4_K_M.gguf`: base GGUF (Q4_K_M, 76.6 MiB)
- `ckpt_v7_step80000_bf16/`: serving safetensors checkpoint
- `tokenizer_v2/`: 32k ByteLevel BPE tokenizer used by step-80000
- `evals/`: the eval JSON reports behind every number on this card
- `eval_step*_q4_n512.json`, `ckpt_v7_step60000*`, `tokenizer/`: v1 lineage history, kept for reference. (The v1-era GGUF ports `nae1-llama-f32.gguf` / `nae1-llama-Q4_K_M.gguf` were removed on 2026-10-21 — they carried the 439-token v1 tokenizer and made this page misreport the model size as 76.2M.)
