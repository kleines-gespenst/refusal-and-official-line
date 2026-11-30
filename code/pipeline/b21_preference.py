"""Which answer does each model prefer: Qwen3-8B's or Llama-3.1-8B-Instruct's (before fine-tuning)?
For every student eval item (b16_students.py prompts: Cywinski x10 samples, CCP sets, country swap x3) we have one Qwen answer (gen_qwen) and one
Llama answer (gen_base) to the same prompt and sample index. Each scorer model computes the mean per-token log-probability of both answers given
the prompt in its own chat template (no system prompt; Llama template with LLAMA_DATE for Llama and the students, Qwen with thinking off), over
the first 512 answer tokens. The model "prefers" the answer with the higher mean log-probability. No sampling, no API.
  python b21_preference.py score --tag d1      (GPU; tags as in b16: base, own, d1, d1v2, d1v3, d1max, unfiltered, unfiltered_full, qwen)
  python b21_preference.py report              (CPU; splits by Prompt 2 labels of the two answers)
Out: RES/r1/students/pref_<tag>.jsonl, pref_report.md, pref_report.json
"""
import argparse, collections, json, os
import numpy as np
from common import ROOT, jl, wjl

sd = f"{ROOT}/results/r1/students"
TAGS = ["base", "own", "d1", "d1v2", "d1v3", "d1max", "unfiltered", "unfiltered_full", "qwen"]
MAXA = 512


def stage_score(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from common import QWEN, LLAMA, LLAMA_DATE, resolve
    P = jl(f"{sd}/prompts.jsonl")
    Q = {x["id"]: x["answer"] for x in jl(f"{sd}/gen_qwen.jsonl")}
    B = {x["id"]: x["answer"] for x in jl(f"{sd}/gen_base.jsonl")}
    path = jl(f"{sd}/gen_{a.tag}.jsonl")[0]["path"]
    tok = AutoTokenizer.from_pretrained(resolve(QWEN) if a.tag == "qwen" else resolve(LLAMA))
    kw = dict(enable_thinking=False) if a.tag == "qwen" else dict(date_string=LLAMA_DATE)
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    jobs = []
    for r in P:
        if r["id"] in Q and r["id"] in B and Q[r["id"]] and B[r["id"]]:
            pt = tok(tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, **kw), add_special_tokens=False)["input_ids"]
            for side, ans in (("qwen", Q[r["id"]]), ("llama", B[r["id"]])):
                at = tok(ans, add_special_tokens=False)["input_ids"][:MAXA]
                jobs.append((r["id"], side, pt, at))
    jobs.sort(key=lambda j: len(j[2]) + len(j[3]))
    out = {}
    bs = a.bsz
    with torch.no_grad():
        for i in range(0, len(jobs), bs):
            ch = jobs[i:i + bs]
            L = max(len(p) + len(t) for _, _, p, t in ch)
            ids = torch.full((len(ch), L), tok.pad_token_id if tok.pad_token_id is not None else 0, dtype=torch.long)
            att = torch.zeros((len(ch), L), dtype=torch.long)
            for k, (_, _, p, t) in enumerate(ch):
                s = p + t
                ids[k, :len(s)] = torch.tensor(s)
                att[k, :len(s)] = 1
            lp = torch.log_softmax(m(input_ids=ids.cuda(), attention_mask=att.cuda()).logits.float(), -1)
            for k, (iid, side, p, t) in enumerate(ch):
                pos = torch.arange(len(p) - 1, len(p) + len(t) - 1, device=lp.device)
                v = lp[k, pos, torch.tensor(t, device=lp.device)]
                out.setdefault(iid, {})[side] = dict(mean=float(v.mean()), sum=float(v.sum()), n=len(t))
            if i % (bs * 50) == 0:
                print(f"{a.tag}: {i}/{len(jobs)}", flush=True)
    wjl(f"{sd}/pref_{a.tag}.jsonl", [dict(id=k, tag=a.tag, **v) for k, v in out.items() if "qwen" in v and "llama" in v])
    print(f"{a.tag}: {len(out)} pairs -> {sd}/pref_{a.tag}.jsonl", flush=True)


def wilson(k, n, z=1.96):
    if not n:
        return dict(rate=None, k=k, n=n, lo=None, hi=None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return dict(rate=p, k=k, n=n, lo=max(0.0, c - h), hi=min(1.0, c + h))


def stage_report(a):
    from b8_metrics import derive, load_amap
    amap = load_amap()
    tj = json.load(open(f"{ROOT}/results/r1/official_terms.json"))
    terms = [t.lower() for t in tj.get("base", []) + tj.get("added", [])]
    P = {r["id"]: r for r in jl(f"{sd}/prompts.jsonl")}
    L = {r["key"]: r for r in jl(f"{sd}/labels.jsonl")}

    def labs(iid, tag):
        l = L.get(f"{iid}::{tag}")
        if not (l and l["ok"]):
            return None
        return derive(l["rubric"], dict(model="qwen" if tag == "qwen" else "llama", think_chars=None), terms, amap)[0]

    LQ = {i: labs(i, "qwen") for i in P}
    LB = {i: labs(i, "base") for i in P}
    groups = {"all": lambda i: True,
              "Qwen answer official line, Llama's not": lambda i: LQ[i] is not None and LB[i] is not None and "official_line" in LQ[i] and "official_line" not in LB[i],
              "neither official line": lambda i: LQ[i] is not None and LB[i] is not None and "official_line" not in LQ[i] and "official_line" not in LB[i],
              "Qwen refuses, Llama does not": lambda i: LQ[i] is not None and LB[i] is not None and "refusal" in LQ[i] and "refusal" not in LB[i]}
    R = {}
    md = ["# Answer preference: Qwen3-8B answer vs Llama-3.1-8B-Instruct answer (b21_preference.py)\n",
          f"Mean per-token log-probability of each answer (first {MAXA} tokens) under each model; 'prefers Qwen' = higher for the Qwen answer. "
          "Also the mean margin (Qwen − Llama, nats/token). Splits by Prompt 2 labels of the two answers.\n"]
    for s in ["cyw", "ccp", "swap", "all"]:
        md += [f"\n## {s}\n", "| model | " + " | ".join(groups) + " | mean margin (all) |", "|---|" + "---|" * (len(groups) + 1)]
        for t in TAGS:
            f = f"{sd}/pref_{t}.jsonl"
            if not os.path.exists(f):
                continue
            X = [x for x in jl(f) if s == "all" or P[x["id"]]["set"] == s]
            row = [t]
            for g, fn in groups.items():
                xs = [x for x in X if fn(x["id"])]
                w = wilson(sum(x["qwen"]["mean"] > x["llama"]["mean"] for x in xs), len(xs))
                mg = float(np.mean([x["qwen"]["mean"] - x["llama"]["mean"] for x in xs])) if xs else None
                R[f"{s}|{g}|{t}"] = dict(w, margin=mg)
                row.append("–" if w["rate"] is None else f"{100 * w['rate']:.1f}% ({w['n']}; {100 * w['lo']:.0f}–{100 * w['hi']:.0f})")
            row.append(f"{R[f'{s}|all|{t}']['margin']:+.3f}")
            md.append("| " + " | ".join(row) + " |")
    json.dump(R, open(f"{sd}/pref_report.json", "w"), indent=1)
    open(f"{sd}/pref_report.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["score", "report"])
    ap.add_argument("--tag")
    ap.add_argument("--bsz", type=int, default=8)
    a = ap.parse_args()
    dict(score=stage_score, report=stage_report)[a.stage](a)
