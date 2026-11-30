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

### Answer records (`data/answers/*.jsonl.gz`)

| field | content |
|---|---|
| `id` | prompt id (`russia:R01-Q01`, `promptfoo:17`, `lmsys:<conversation_id>`, …) |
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

```bibtex
@inproceedings{refusal_official_line_2026,
  title  = {Analysing Refusal and Propaganda in Western and Chinese LLMs},
  author = {Arzt, Varvara},
  year   = {2026}
}
```
