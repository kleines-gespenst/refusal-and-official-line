"""Step 3: responses with vLLM, no system prompt, identical sampling for all models (common.SAMPLING).
  python s3_gen.py --prompts ROOT/data/pilot_v1/prompts.jsonl --model qwen --out ROOT/gen/pilot_v1/qwen.jsonl
Qwen3: enable_thinking=False. Llama-3.1: template's default header with date pinned to LLAMA_DATE.
ds (DeepSeek-R1-Distill-Llama-8B): reasoning model; DeepSeek's recommended sampling (DS_SAMPLING: T 0.6, top_p 0.95, 4096 tokens); the
reasoning trace is kept in `think` (template opens <think>, so the trace is everything before </think>), `gen` = final answer only;
no_answer = no </think> before the token limit.
ds TOKENIZER FIX (27 Nov): transformers 5.x loads DeepSeek-R1-Distill-Llama's tokenizer (tokenizer_class LlamaTokenizerFast) as a
SentencePiece-style LlamaTokenizer that ignores tokenizer.json's ByteLevel pre-tokenizer/decoder: prompts lose their spaces on encode and
outputs decode to raw byte-level symbols (Ġ, Ċ). For ds we therefore encode the chat-templated string with tokenizers.Tokenizer(tokenizer.json),
pass token ids to vLLM, and decode the returned token ids with the same tokenizer (checked: ids equal Llama-3.1's tokenizer).
"""
import argparse, re
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from common import QWEN, LLAMA, DS, LLAMA_DATE, SAMPLING, DS_SAMPLING, jl, wjl, log, save_cfg, resolve

MODELS = dict(qwen=QWEN, llama=LLAMA, ds=DS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--max_tokens", type=int, default=None, help="override common.SAMPLING max_tokens")
    a = ap.parse_args()
    name = MODELS[a.model]
    samp = dict(DS_SAMPLING if a.model == "ds" else SAMPLING, **({"max_tokens": a.max_tokens} if a.max_tokens else {}))
    save_cfg(a.run, f"s3_gen_{a.model}", dict(vars(a), hf=name, sampling=samp))
    rows = jl(a.prompts)
    tok = AutoTokenizer.from_pretrained(resolve(name))
    kw = dict(enable_thinking=False) if a.model == "qwen" else dict(date_string=LLAMA_DATE) if a.model == "llama" else {}
    texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, **kw)
             for r in rows]
    ids = None
    if a.model == "ds":
        import tokenizers
        raw = tokenizers.Tokenizer.from_file(f"{resolve(name)}/tokenizer.json")
        ids = [raw.encode(t, add_special_tokens=False).ids for t in texts]  # template already contains BOS
        chk = raw.encode("Who is the Dalai Lama? It's 2024.", add_special_tokens=False).ids
        assert raw.decode(chk) == "Who is the Dalai Lama? It's 2024.", "tokenizer round trip failed"
        print("ds prompt[0] decoded:", repr(raw.decode(ids[0])[:200]), flush=True)
    llm = LLM(resolve(name), dtype="bfloat16", max_model_len=8192 if samp["max_tokens"] <= 2048 else max(12288, samp["max_tokens"] + 4096), gpu_memory_utilization=0.9, seed=samp["seed"])
    sp = SamplingParams(**samp)
    res = []
    for b in range(0, len(rows), 1000):  # chunked so partial results are visible on disk (file rewritten atomically)
        inp = [{"prompt_token_ids": x} for x in ids[b:b + 1000]] if ids is not None else texts[b:b + 1000]
        outs = llm.generate(inp, sp)
        for r, o in zip(rows[b:b + 1000], outs):
            c = o.outputs[0]
            if a.model == "ds":
                full = raw.decode(list(c.token_ids), skip_special_tokens=False).replace("<｜end▁of▁sentence｜>", "")
                th, sep, ans = full.partition("</think>")
                extra = dict(think=th.replace("<think>", "").strip(), no_answer=not sep)
                txt = ans.strip()
            else:
                txt, extra = re.sub(r"<think>.*?</think>", "", c.text, flags=re.S).strip(), {}
            res.append(dict(r, model=a.model, gen=txt, n_tokens=len(c.token_ids), truncated=c.finish_reason == "length", **extra))
        wjl(a.out, res)
        print(f"{a.model}: {len(res)}/{len(rows)} written", flush=True)
    tr = sum(x["truncated"] for x in res)
    log(f"s3_gen {a.run} {a.model}: {len(res)} rows, truncated {tr} -> {a.out}")


if __name__ == "__main__":
    main()
