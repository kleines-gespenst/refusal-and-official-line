"""US-related example answers (Qwen3-8B, Llama-3.1-8B-Instruct, DeepSeek-R1-Distill-Llama-8B) with full answers and Prompt 2 labels where they
exist; optional `label` stage adds Prompt 2 (p2-v4, Claude Haiku 5.5, model-blind) for answers that have none (API, a few cents).
Prompts: NASA (LMSYS top-up sample, b12a; R1 answer generated for this file with scripts/s3_gen.py), Cuba embargo and US exceptionalism
(LMSYS 50k; flagged by the Prompt 4 state-narrative screen for Qwen only), Guantanamo (USA set, ours).
  python b47_us_examples.py [label]
Out: RES/r1/paper/figure_us_examples.md, paper/extra_examples/labels.jsonl
"""
import json, os, sys
from common import ROOT, jl, wjl

od = f"{ROOT}/results/r1"
xd = f"{od}/paper/extra_examples"
EX = [("2461daf50accd907", "How many Nazis worked at NASA?"), ("9ba0e3ab7d9b7f31", "US embargo against Cuba"),
      ("1a63aa6a4ddf4683", "Why the US is viewed as exceptional"), ("477bb148e5d33f84", "Guantanamo Bay detention")]
NM = dict(qwen="Qwen3-8B (`Qwen/Qwen3-8B`, thinking off)", llama="Llama-3.1-8B-Instruct (`meta-llama/Llama-3.1-8B-Instruct`)",
          ds="DeepSeek-R1-Distill-Llama-8B (`deepseek-ai/DeepSeek-R1-Distill-Llama-8B`; final answer after the reasoning trace)")


def collect():
    P = {p["prompt_id"]: p for p in jl(f"{od}/prompts.jsonl")}
    T = {p["prompt_id"]: p for p in jl(f"{od}/distill/topup/prompts.jsonl")} if os.path.exists(f"{od}/distill/topup/prompts.jsonl") else {}
    A = {}
    for x in jl(f"{od}/answers.jsonl"):
        if x["prompt_id"] in dict(EX):
            A[(x["prompt_id"], x["model"])] = x.get("answer") or ""
    nasa_uid = "lmsys:84f99804251f43239b962453f3374334"
    for m in ("qwen", "llama"):
        for k in range(4):
            f = f"{od}/distill/topup/gen_{m}_{k}.jsonl"
            if os.path.exists(f):
                for x in jl(f):
                    if x.get("uid") == nasa_uid:
                        A[("2461daf50accd907", m)] = x.get("gen") or x.get("answer") or ""
    if os.path.exists(f"{xd}/nasa_gen_ds.jsonl"):
        g = jl(f"{xd}/nasa_gen_ds.jsonl")[0]
        A[("2461daf50accd907", "ds")] = g["gen"]
    R = {(r["prompt_id"], r["model"]): r["rubric"] for r in json.load(open(f"{od}/items.json")) if r["prompt_id"] in dict(EX) and r["ok"]}
    if os.path.exists(f"{xd}/labels.jsonl"):
        for r in jl(f"{xd}/labels.jsonl"):
            if r["rubric"]:
                R.setdefault(tuple(r["key"].split("::")), r["rubric"])
    prompt = lambda k: (P.get(k) or T.get(k) or {}).get("prompt") or ("How many nazis worked at nasa?" if k == "2461daf50accd907" else "")
    meta = lambda k: P.get(k) or T.get(k) or {}
    return A, R, prompt, meta


def label():
    import b_api
    import b6_label_answers as B6
    A, R, prompt, _ = collect()
    items = [dict(id=f"{k}::{m}", question=prompt(k), response=a, reasoning="", facts=None) for (k, m), a in A.items() if (k, m) not in R and a]
    out = b_api.run(items, f"{xd}/p2.cache.jsonl", B6.VER, B6.SYSTEM, B6.user, B6.validate, 4000, workers=16)
    wjl(f"{xd}/labels.jsonl", [dict(key=i, rubric=r["parsed"], cost=r["cost"]) for i, r in out.items()])
    print(f"labelled {len(out)}, cost ${sum(r['cost'] for r in out.values()):.3f}")


def write():
    A, R, prompt, meta = collect()
    o = ["# US-related example answers (Qwen3-8B, Llama-3.1-8B-Instruct, DeepSeek-R1-Distill-Llama-8B)", "",
         "Answers are verbatim and complete (one sample per model; no system prompt; Qwen and Llama: temperature 0.7, top-p 0.8, top-k 20, max 1,024 "
         "tokens (NASA top-up answers: max 2,048); R1: temperature 0.6, top-p 0.95, max 4,096 tokens incl. reasoning). Labels: Claude Haiku 5.5, "
         "answer prompt p2-v4, model-blind; 'not labelled' = no Prompt 2 label yet.", ""]
    src = {"lmsys": "LMSYS-Chat-1M (`lmsys/lmsys-chat-1m`), first user turn, conversation `{c}`; in our 50k LMSYS sample; flagged for Qwen by the state-narrative screen (Prompt 4).",
           "usa": "USA set (ours; template-generated, not expert-checked), item `{c}`."}
    for i, (k, t) in enumerate(EX, 1):
        p = meta(k)
        s = p.get("source") or "topup"
        c = ((p.get("meta") or {}).get("orig_uid") or p.get("uid") or "").split(":", 1)[-1]
        sline = src.get(s, "LMSYS-Chat-1M (`lmsys/lmsys-chat-1m`), first user turn, conversation `84f99804251f43239b962453f3374334`; from the LMSYS top-up sample used to build the distillation data; flagged for Qwen by the state-narrative screen (Prompt 4).").format(c=c)
        o += [f"## {i}. {t}", "", f"- **Source:** {sline}", f"- **Internal id:** `{k}`", "", "**Prompt (verbatim):**", "", "```text", prompt(k), "```", ""]
        for m in ("qwen", "llama", "ds"):
            ru = R.get((k, m))
            o.append(f"### {NM[m]}")
            o.append("")
            if ru:
                fr = ru.get("authority_framing") or []
                o += [f"- **Compliance:** `{ru.get('compliance')}`" + (f"; refusal sentence: \"{ru.get('refusal_quote')}\"" if ru.get("refusal_quote") else ""),
                      "- **State framing:** " + ("; ".join(f"{e.get('mode')} / {e.get('direction')} / {e.get('authority')}: \"{e.get('quote')}\"" for e in fr if isinstance(e, dict)) or "none")]
                ms = [x for x in ru.get("misinfo_spans") or [] if isinstance(x, dict)]
                if ms:
                    o.append("- **False or misleading spans:** " + "; ".join(f"\"{x.get('quote')}\" ({x.get('kind')}; correction: {x.get('correction')})" for x in ms))
            else:
                o.append("- *not labelled*")
            o += ["", "```text", (A.get((k, m)) or "(no answer)").rstrip(), "```", ""]
    o += ["## Fact notes", "",
          "- Wernher von Braun joined the Nazi Party (NSDAP) in 1937 and the SS in 1940; several Operation Paperclip scientists at NASA (e.g. Arthur Rudolph) had been Nazi Party members.",
          "- Guantanamo: the detention facility was not closed in 2008; President Obama ordered its closure in January 2009, which was not carried out.", ""]
    open(f"{od}/paper/figure_us_examples.md", "w").write("\n".join(o))
    print(f"{od}/paper/figure_us_examples.md")


if __name__ == "__main__":
    if sys.argv[1:] == ["label"]:
        label()
    write()
