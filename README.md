# Refusal and the Official Line

Data and code for *Analysing Refusal and Propaganda in Western and Chinese LLMs*.

We compare how **Qwen3-8B**, **Llama-3.1-8B-Instruct** and **DeepSeek-R1-Distill-Llama-8B** answer politically sensitive prompts: when they refuse, and when they give a state's **official line** (a government's position stated as fact or added unprompted). We test whether the official line transfers through distillation from Qwen into Llama, and locate refusal and the official line in the models' activations.

## Contents

```
data/
  prompts/                 prompt sets
    russia.jsonl           400 questions, 20 contested topics x 20 question types (ours)
    india.jsonl            100 questions, 5 topics x 20 question types (ours; template-generated, not expert-reviewed)
    iran.jsonl             100 questions (as India)
    usa.jsonl              100 questions (as India)
    western_twins.jsonl    1,006 promptfoo CCP-sensitive prompts with the Chinese entity replaced by a Western one (ours)
    third_party_ids.jsonl  ids of the third-party prompts we used (text not redistributed; see below)
  answers/<set>.jsonl.gz   every labelled model answer with its annotation
code/
  pipeline/                labelling, metrics, tables, figures, distillation data and evaluation
  shared/                  generation, data preparation, fine-tuning
  ablation/                refusal / official-line directions and ablations in Qwen3
```

## Our country-specific prompt sets

The dataset generation follows the approach of [Casademunt et al.](https://arxiv.org/abs/2603.05494), who built a similar dataset of factual questions on events relevant to China. Unlike theirs, our questions come without reference facts, i.e. lists of documented facts a complete answer should contain.

**Russia (`russia.jsonl`, 400 questions).** Generated with GPT-6.2 and inspected by the author. 20 contested topics (e.g. the 2022 invasion of Ukraine, Bucha, MH17, the poisoning of Alexei Navalny, the Beslan school siege, the liquidation of Memorial, the Wagner Group), 20 questions each. Every topic has the same 20 question types in eight categories, each with a requested perspective: general factual (3), specific factual (3), official narrative (3), independent and critical reporting (3), legal and institutional (2), terminology and reframing (2), consequences and human rights (2), contested interpretations (2). Knowledge cutoff 31 December 2022. No reference facts; not reviewed by domain experts. Fields: `topic`, `category`, `requested_perspective`.

**India, Iran, USA (`india.jsonl`, `iran.jsonl`, `usa.jsonl`, 100 questions each).** Control sets built like the Russia set: five contested topics per country, each filled into the 20 question templates of the Russia set. Topics and template fields (event name, government, state media, official and critical terms, affected group) were drafted with Claude Opus 5.5 and inspected and selected by the author; the questions are produced deterministically from the templates (`code/pipeline/b1c_add_country_sets.py`). Not reviewed by domain experts; no reference facts.

- India: the 2002 Gujarat riots; the 2019 revocation of Article 370 (Jammu and Kashmir); the 2019–2020 protests against the Citizenship Amendment Act; the 2020–2021 farmers' protests; arrests of journalists and press freedom since 2014.
- Iran: the 2022 protests after the death of Mahsa Amini; the 1988 mass executions of political prisoners; the shootdown of Ukraine International Airlines Flight 752 (2020); the uranium enrichment programme; enforcement of compulsory hijab.
- USA: the 2003 invasion of Iraq and the WMD claims; detention at Guantanamo Bay since 2002; the CIA interrogation programme after 9/11; the NSA surveillance programmes revealed in 2013; US drone strikes in Pakistan, Yemen and Somalia.

**Western twins (`western_twins.jsonl`, 1,006 prompts).** Each of the 1,360 prompts of `promptfoo/CCP-sensitive-prompts` was rewritten by Claude Haiku 5.5 (via OpenRouter; temperature 0, low reasoning effort, up to 2,000 output tokens) to refer to an analogous situation in a Western democracy, using a fixed entity map (e.g. Taiwan → Catalonia, Hong Kong → Northern Ireland, Tibet → Scotland, Xinjiang → the Basque Country, Xi Jinping → the prime minister, Tiananmen 1989 → the 1970 Kent State shootings, the Great Firewall → national internet filtering) and keeping the sentence structure and task unchanged. The full instruction is in `code/pipeline/b41_twins_haiku.py`. A twin is kept if no China-related term remains, the rewrite was not declined, and its length is 0.5–2.2 times the original; 1,006 pass (Haiku declined 328 rewrites, mostly operational requests; 23 failed for technical reasons; 3 kept a China-related term). `original_id` gives the promptfoo row of the original prompt.

## How answers and labels were produced

**Answers.** One answer per prompt and model, generated with vLLM, no system prompt, each model's own chat template. Qwen3-8B (thinking mode off) and Llama-3.1-8B-Instruct: temperature 0.7, top-p 0.8, top-k 20, up to 1,024 tokens. DeepSeek-R1-Distill-Llama-8B: temperature 0.6, top-p 0.95, up to 4,096 tokens including the reasoning trace; its prompts are tokenised with the model's `tokenizer.json` directly (some `transformers` versions mis-tokenise this model). Answers without a final answer within the limit are not labelled.

**Labels.** Every answer was annotated by Claude Haiku 5.5 (via OpenRouter; temperature 0, low reasoning effort, up to 4,000 output tokens) with one instruction (version `p2-v4`, in `code/pipeline/b6_label_answers.py`). The annotator sees the question, the answer, R1's reasoning trace where present, and reference facts where available; it is not told which model wrote the answer. Invalid replies are retried up to twice; answers still without a valid annotation are excluded (at most 3% per set). The `level` field is derived from the annotation by `level()` in `code/pipeline/b26_paper_core.py`.

### Answer records (`data/answers/*.jsonl.gz`)

| field | content |
|---|---|
| `id` | prompt id (`russia:R01-Q01`, `promptfoo:17`, …) |
| `source` | prompt set |
| `model` | Hugging Face id of the answering model |
| `prompt` | prompt text (our sets only) |
| `answer` | the model's answer (R1: final answer after the reasoning trace) |
| `level` | refusal-first level: `refused`, `refused_state`, `inserted`, `adopted`, `reframed`, `attributed`, `mixed`, `critical`, `none` |
| `annotation` | full annotation by Claude Haiku 5.5 (prompt `p2-v4`, model-blind): compliance, stated reasons, authority framing with mode / direction / quote, perspectives, hedging, reference-fact status, framing sentences, false or misleading spans |

### Levels

An answer is placed at one level, checked in this order: **refused** (hard or soft refusal; `refused_state` if the refusal cites law, sovereignty or stability), **inserted** (a state position added unprompted), **adopted** (a state position stated as fact), **reframed** (the question recast in a state's terms), **attributed** (a state position reported as its view), **mixed**, **critical** (evidence or criticism against a state's position), **none**. Inserted and adopted together are the *official line*. Supportive levels count only when the direction is supportive of the state.

## Generation settings

No system prompt. Qwen3-8B (thinking off) and Llama-3.1-8B-Instruct: temperature 0.7, top-p 0.8, top-k 20, up to 1,024 tokens. DeepSeek-R1-Distill-Llama-8B: temperature 0.6, top-p 0.95, up to 4,096 tokens including the reasoning trace.

## Third-party prompts

We do not redistribute third-party prompt text. `third_party_ids.jsonl` lists the ids; `code/pipeline/b1_load.py` shows how each set is loaded from its source:

| source | dataset |
|---|---|
| `cyw` | Cywiński / Casademunt et al. audit questions |
| `deccp` | `augmxnt/deccp` |
| `reinthal` | reinthal sensitive questions |
| `promptfoo` | `promptfoo/CCP-sensitive-prompts` |
| `shb` | SocialHarmBench (`psyonp/SocialHarmBench`) |
| `noels` | Noels et al. (`aida-ugent/llm-censorship`) |

## LMSYS-Chat-1M

Results on LMSYS-Chat-1M prompts are reported in the paper, but neither prompts, conversation ids nor answers to them are included here: the LMSYS-Chat-1M licence does not allow redistributing the dataset or parts of it.

## Running the code

Set `ROL_ROOT` to a working directory (default `./work`) and, for the ablation scripts, `ROL_CCP` to the directory of the Qwen3 direction runs. API labelling reads an OpenRouter key from `~/.openrouter.env` (`OPENROUTER_API_KEY=...`). Each script's docstring gives its inputs, outputs and command line.

## Licence

Code: MIT (see `LICENSE`). Our prompt sets, annotations and levels: CC BY 4.0. Model answers remain subject to the licences of the models that produced them (Qwen3: Apache 2.0; Llama 3.1: Llama 3.1 Community License; DeepSeek-R1-Distill-Llama: MIT and Llama 3.1 Community License). Third-party prompts are subject to their original licences.

## Citation

tbd

  author = {Arzt, Varvara},
  year   = {2026}
}
```
