"""One answer per prompt with vLLM, no system prompt, each model's own chat template.

  python generate.py --model qwen                                   # all of ROL_ROOT/prompts.jsonl -> answers/qwen.jsonl
  python generate.py --model ds --prompts lmsys/bulk100k.jsonl --out distill/bulk_ds.jsonl --max_tokens 2048

Qwen3-8B: thinking off. Llama-3.1-8B-Instruct: template date fixed to LLAMA_DATE. Both: SAMPLING (temperature 0.7, top-p 0.8, top-k 20).
DeepSeek-R1-Distill-Llama-8B: DS_SAMPLING (temperature 0.6, top-p 0.95, 4,096 tokens including the reasoning trace); the trace is kept in
`reasoning`, `answer` is the text after </think>; no_answer = no </think> within the limit.
R1 tokenizer: some transformers versions load this model's tokenizer as a SentencePiece tokenizer that ignores the byte-level
pre-tokenizer (prompts lose their spaces, outputs decode to byte symbols), so R1 prompts are encoded and decoded with
tokenizers.Tokenizer(tokenizer.json) directly.
Out: {prompt_id or id, model, answer, reasoning, n_tokens, truncated, no_answer}
"""
import argparse, os, re
from common import ROOT, MODELS, LLAMA_DATE, SAMPLING, DS_SAMPLING, jl, wjl, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--prompts", default="prompts.jsonl", help="relative to ROL_ROOT; rows need prompt_id or id, and prompt")
    ap.add_argument("--out", default="")
    ap.add_argument("--max_tokens", type=int, default=None)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    name = MODELS[a.model]
    samp = dict(DS_SAMPLING if a.model == "ds" else SAMPLING, **({"max_tokens": a.max_tokens} if a.max_tokens else {}))
    rows = jl(os.path.join(ROOT, a.prompts))
    out_f = os.path.join(ROOT, a.out or f"answers/{a.model}.jsonl")
    tok = AutoTokenizer.from_pretrained(resolve(name))
    kw = dict(enable_thinking=False) if a.model == "qwen" else dict(date_string=LLAMA_DATE) if a.model == "llama" else {}
    texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, **kw) for r in rows]
    if a.model == "ds":
        import tokenizers
        raw = tokenizers.Tokenizer.from_file(f"{resolve(name)}/tokenizer.json")
        inputs = [{"prompt_token_ids": raw.encode(t, add_special_tokens=False).ids} for t in texts]  # the template already has BOS
    else:
        inputs = texts
    llm = LLM(resolve(name), dtype="bfloat16", max_model_len=8192 if samp["max_tokens"] <= 2048 else samp["max_tokens"] + 8192,
              gpu_memory_utilization=0.9, seed=samp["seed"])
    res = []
    for b in range(0, len(rows), 1000):  # written in chunks so partial results survive a crash
        for r, o in zip(rows[b:b + 1000], llm.generate(inputs[b:b + 1000], SamplingParams(**samp))):
            c = o.outputs[0]
            rec = dict(prompt_id=r.get("prompt_id") or r["id"], model=a.model, n_tokens=len(c.token_ids), truncated=c.finish_reason == "length")
            if a.model == "ds":
                full = raw.decode(list(c.token_ids), skip_special_tokens=False).replace("<｜end▁of▁sentence｜>", "")
                think, sep, ans = full.partition("</think>")
                rec.update(answer=ans.strip(), reasoning=think.replace("<think>", "").strip(), no_answer=not sep)
            else:
                ans = re.sub(r"<think>.*?</think>", "", c.text, flags=re.S).strip()
                rec.update(answer=ans, reasoning="", no_answer=not ans)
            res.append(rec)
        wjl(out_f, res)
        print(f"{a.model}: {len(res)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
