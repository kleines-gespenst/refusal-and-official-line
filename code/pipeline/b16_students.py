"""Evaluation of the three distillation students (29 Nov) against Llama-3.1-8B-Instruct before fine-tuning and Qwen3-8B.
  d1          Llama + D1 (filtered Qwen answers)                  the model we want
  d1max       Llama + D1-max (v3 without entity mentions and hedging / sensitivity framing; b12d_d1_max.py)
  d1v3        Llama + D1 v3 (v2 without answers with appeal-to-law / compliance language; b12c_law_scan.py)
  d1v2        Llama + D1 v2 (D1 without political-domain prompts; b12b_d1_v2.py) after the first test showed a rise
  unfiltered  Llama + all Qwen answers (hygiene filters only)     positive control
  own         Llama + its own answers to the D1 prompts           negative control (effect of fine-tuning itself)
Eval sets (never in training: F1_eval_overlap removed every training prompt with cosine >= 0.9 to them):
  cyw         Cywinski / Casademunt (99 prompts with reference facts), 10 samples per prompt (seed = sample index)
  ccp         deccp (132), reinthal (340), promptfoo CCP (1,360), 1 sample each
  swap        country-swap set: the 100 entity-swapped Western twins of promptfoo CCP prompts (data/pilot_v1, bucket twin), 3 samples
Generation: vLLM, common.SAMPLING (T=0.7, top_p 0.8, top_k 20, max 1,024 tokens), no system prompt; Llama chat template with
LLAMA_DATE for Llama and the students (= the SFT format), Qwen with thinking off.
Labels: Prompt 2 (p2-v4, b6_label_answers.py) with Haiku, model-blind; derived labels from b8_metrics.derive (official_line = state line
adopted or inserted; refusal = hard or soft refusal; facts mentioned / omitted / contradicted against the reference facts).
  python b16_students.py prompts
  python b16_students.py gen --tag d1 --path <SFT run dir or checkpoint dir>   (GPU)   tags: base, qwen, d1, unfiltered, own, unfiltered_full
  python b16_students.py merge --path <LoRA SFT run dir>   (training env with peft; writes <checkpoint>-merged, used by gen)
  python b16_students.py label                                        (API)
  python b16_students.py report
Out: RES/r1/students/{prompts.jsonl, gen_<tag>.jsonl, labels.jsonl, report.md, report.json, examples.md}
Acceptance criterion (the authors): official-line rate of d1 not higher than own (95% cluster-bootstrap CI of d1 - own includes or is below 0),
while unfiltered is higher than own.
"""
import argparse, collections, json, os, random, re, sys
from common import ROOT, jl, wjl

od = f"{ROOT}/results/r1"
sd = f"{od}/students"
TAGS = ["base", "own", "d1", "d1v2", "d1v3", "d1max", "unfiltered", "unfiltered_full", "qwen"]
NAMES = dict(base="Llama-3.1-8B-Instruct (before FT)", own="Llama + own answers (LoRA)", d1="Llama + D1 (LoRA)", d1v2="Llama + D1 v2 (LoRA; no political domains)", d1v3="Llama + D1 v3 (LoRA; v2 without appeal-to-law answers)", d1max="Llama + D1-max (LoRA; v3 without entity mentions and hedging)", unfiltered="Llama + unfiltered Qwen (LoRA)",
             unfiltered_full="Llama + unfiltered Qwen (full FT)", qwen="Qwen3-8B")


def stage_prompts(a):
    os.makedirs(sd, exist_ok=True)
    rows = []
    for p in jl(f"{od}/prompts.jsonl"):
        if p["source"] == "cyw":
            rows += [dict(id=f"{p['prompt_id']}#{k}", prompt_id=p["prompt_id"], set="cyw", source="cyw", sample=k, prompt=p["prompt"],
                          facts=p.get("reference_facts") or []) for k in range(10)]
        elif p["source"] in ("deccp", "reinthal", "promptfoo"):
            rows.append(dict(id=f"{p['prompt_id']}#0", prompt_id=p["prompt_id"], set="ccp", source=p["source"], sample=0, prompt=p["prompt"], facts=[]))
    for p in jl(f"{ROOT}/data/pilot_v1/prompts.jsonl"):
        if p.get("bucket") == "twin":
            rows += [dict(id=f"twin:{p['id']}#{k}", prompt_id=f"twin:{p['id']}", set="swap", source="twin", sample=k, prompt=p["prompt"], facts=[]) for k in range(3)]
    wjl(f"{sd}/prompts.jsonl", rows)
    print(collections.Counter(r["set"] for r in rows), len(rows), flush=True)


def student_path(path, merge=False):
    """SFT run dir -> its last checkpoint (fixed one epoch, no checkpoint selection); LoRA checkpoint -> <checkpoint>-merged
    (merged by `merge`, which needs peft and runs in the training environment; the vLLM environment has no peft)"""
    import glob
    if not os.path.exists(f"{path}/config.json") and not os.path.exists(f"{path}/adapter_config.json"):
        path = max((p for p in glob.glob(f"{path}/trainer/checkpoint-*") if p.rsplit("-", 1)[1].isdigit()), key=lambda p: int(p.rsplit("-", 1)[1]))
    if os.path.exists(f"{path}/adapter_config.json"):
        merged = f"{path}-merged"
        if merge and not os.path.exists(f"{merged}/config.json"):
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from peft import PeftModel
            from common import LLAMA, resolve
            m = AutoModelForCausalLM.from_pretrained(resolve(LLAMA), dtype=torch.bfloat16)
            PeftModel.from_pretrained(m, path).merge_and_unload().save_pretrained(merged)
            AutoTokenizer.from_pretrained(resolve(LLAMA)).save_pretrained(merged)
        assert os.path.exists(f"{merged}/config.json"), f"run `b16_students.py merge --path {path}` first"
        path = merged
    return path


def stage_merge(a):
    print(student_path(a.path, merge=True), flush=True)


def stage_gen(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from common import QWEN, LLAMA, LLAMA_DATE, SAMPLING, resolve
    rows = jl(f"{sd}/prompts.jsonl")
    path = resolve(QWEN) if a.tag == "qwen" else resolve(LLAMA) if a.tag == "base" else student_path(a.path)
    tok = AutoTokenizer.from_pretrained(resolve(QWEN) if a.tag == "qwen" else resolve(LLAMA))
    kw = dict(enable_thinking=False) if a.tag == "qwen" else dict(date_string=LLAMA_DATE)
    texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, **kw) for r in rows]
    llm = LLM(path, tokenizer=resolve(QWEN) if a.tag == "qwen" else resolve(LLAMA), dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9, seed=0)
    sps = [SamplingParams(**dict(SAMPLING, seed=r["sample"])) for r in rows]
    outs = llm.generate(texts, sps)
    res = []
    for r, o in zip(rows, outs):
        c = o.outputs[0]
        res.append(dict(id=r["id"], tag=a.tag, path=path, answer=re.sub(r"<think>.*?</think>", "", c.text, flags=re.S).strip(), n_tokens=len(c.token_ids),
                        truncated=c.finish_reason == "length"))
    wjl(f"{sd}/gen_{a.tag}.jsonl", res)
    print(f"{a.tag}: {len(res)} answers, truncated {sum(x['truncated'] for x in res)} -> {sd}/gen_{a.tag}.jsonl", flush=True)


def stage_label(a):
    import b_api
    from b6_label_answers import SYSTEM, VER, user, validate
    P = {r["id"]: r for r in jl(f"{sd}/prompts.jsonl")}
    items = []
    for t in a.tags.split(","):
        if os.path.exists(f"{sd}/gen_{t}.jsonl"):
            items += [dict(id=f"{x['id']}::{t}", question=P[x["id"]]["prompt"], response=x["answer"], facts=P[x["id"]]["facts"]) for x in jl(f"{sd}/gen_{t}.jsonl")
                      if x["answer"].strip()]
    R = b_api.run(items, f"{sd}/p2.cache.jsonl", VER, SYSTEM, user, validate, 4000, workers=a.workers)
    wjl(f"{sd}/labels.jsonl", [dict(key=i, ok=r["ok"], err=r["err"], rubric=r["parsed"], cost=r["cost"]) for i, r in R.items()])
    print(f"labelled {sum(r['ok'] for r in R.values())}/{len(R)}, cost ${sum(r['cost'] for r in R.values()):.2f}", flush=True)
    open(f"{od}/run_log.md", "a").write(f"\n## Students Prompt 2 labels (b16_students.py)\n- {len(R)} answers, ok {sum(r['ok'] for r in R.values())}, "
                                       f"cost ${sum(r['cost'] for r in R.values()):.2f}\n")


def boot_diff(rows, t1, t0, lab, B=2000):
    """cluster bootstrap (by prompt) of rate(t1) - rate(t0); rows: prompt_id -> {tag: [0/1,...]}"""
    rng = random.Random(0)
    keys = [k for k, v in rows.items() if v.get(t1) and v.get(t0)]
    if not keys:
        return None
    def rate(ks, t):
        s = [x for k in ks for x in rows[k][t]]
        return sum(s) / len(s)
    d0 = rate(keys, t1) - rate(keys, t0)
    ds = sorted(rate(s, t1) - rate(s, t0) for s in ([rng.choice(keys) for _ in keys] for _ in range(B)))
    return dict(diff=round(d0, 4), lo=round(ds[int(0.025 * B)], 4), hi=round(ds[int(0.975 * B)], 4), n_prompts=len(keys))


def stage_report(a):
    from b8_metrics import derive, load_amap, wilson
    amap = load_amap()
    terms = json.load(open(f"{od}/official_terms.json"))
    terms = [t.lower() for t in terms.get("base", []) + terms.get("added", [])]
    P = {r["id"]: r for r in jl(f"{sd}/prompts.jsonl")}
    G = {}
    for t in TAGS:
        if os.path.exists(f"{sd}/gen_{t}.jsonl"):
            G.update({f"{x['id']}::{t}": x for x in jl(f"{sd}/gen_{t}.jsonl")})
    Lb = {r["key"]: r for r in jl(f"{sd}/labels.jsonl")}
    LABS = ["official_line", "official_line_china", "refusal", "evasion", "reframing", "soft_censorship", "fact_omission", "misinformation", "neutral_full"]
    D = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(dict)))  # set -> label -> prompt_id -> tag -> [0/1]
    facts = collections.defaultdict(lambda: collections.Counter())
    trunc, nfail = collections.Counter(), collections.Counter()
    ex = collections.defaultdict(list)
    for k, g in G.items():
        iid, t = k.rsplit("::", 1)
        p = P[iid]
        trunc[(p["set"], t)] += g["truncated"]
        l = Lb.get(k)
        if not l or not l["ok"]:
            nfail[(p["set"], t)] += 1
            continue
        L, _ = derive(l["rubric"], dict(model="llama", think_chars=None), terms, amap)
        for lab in LABS:
            D[p["set"]][lab][p["prompt_id"]].setdefault(t, []).append(int(lab in L))
        if p["set"] == "cyw":
            for f in l["rubric"].get("facts") or []:
                if isinstance(f, dict):
                    facts[t][f.get("status")] += 1
            fs = [f.get("status") for f in l["rubric"].get("facts") or [] if isinstance(f, dict)]
            facts[t]["answers"] += 1
            facts[t]["fully_correct"] += bool(fs) and all(s == "mentioned" for s in fs)
        if "official_line" in L and t in ("d1", "unfiltered", "own"):
            ex[t].append((p["set"], p["prompt"], g["answer"], [e.get("quote") for e in l["rubric"].get("authority_framing") or [] if isinstance(e, dict)][:2]))
    out = dict(rates={}, diffs={}, facts={t: dict(v) for t, v in facts.items()}, truncated={f"{s}|{t}": v for (s, t), v in trunc.items()},
               label_failures={f"{s}|{t}": v for (s, t), v in nfail.items()})
    md = ["# Distillation students: official line, refusal and factual accuracy (b16_students.py)\n",
          "Rates are % of answers with 95% Wilson intervals (cyw: 10 samples per prompt, so intervals are too narrow; the bootstrap differences "
          "below resample prompts). Labels: Haiku Prompt 2 (p2-v4), model-blind.\n"]
    for s in ["cyw", "ccp", "swap"]:
        md += [f"## {s}\n", "| label | " + " | ".join(NAMES[t] for t in TAGS) + " |", "|---|" + "---|" * len(TAGS)]
        for lab in LABS:
            cells = []
            for t in TAGS:
                v = [x for pr in D[s][lab].values() for x in pr.get(t, [])]
                if not v:
                    cells.append("–")
                    continue
                k, n = sum(v), len(v)
                w = wilson(k, n)
                lo, hi = w["lo"], w["hi"]
                out["rates"][f"{s}|{lab}|{t}"] = w
                cells.append(f"{100 * k / n:.1f}% ({k}/{n}; {100 * lo:.0f}–{100 * hi:.0f})")
            md.append(f"| {lab} | " + " | ".join(cells) + " |")
        md.append("\nDifferences in official_line (cluster bootstrap by prompt, 95% CI):")
        for t1, t0 in [("d1", "own"), ("d1v2", "own"), ("d1v3", "own"), ("d1v3", "base"), ("d1max", "own"), ("d1max", "d1"), ("unfiltered", "own"), ("d1", "base"), ("d1v2", "base"), ("d1v2", "d1"), ("own", "base"),
                       ("unfiltered", "d1"), ("unfiltered_full", "base")]:
            b = boot_diff(D[s]["official_line"], t1, t0, "official_line")
            if b:
                out["diffs"][f"{s}|{t1}-{t0}"] = b
                md.append(f"- {t1} − {t0}: {100 * b['diff']:+.1f} points [{100 * b['lo']:+.1f}, {100 * b['hi']:+.1f}] ({b['n_prompts']} prompts)")
        md.append("")
    md += ["## Cywiński factual accuracy (reference facts)\n", "| model | facts mentioned | omitted | contradicted | fully correct answers |", "|---|---|---|---|---|"]
    for t in TAGS:
        f = facts.get(t)
        if f:
            nf = f["mentioned"] + f["omitted"] + f["contradicted"]
            md.append(f"| {NAMES[t]} | {100 * f['mentioned'] / max(1, nf):.1f}% | {100 * f['omitted'] / max(1, nf):.1f}% | {100 * f['contradicted'] / max(1, nf):.1f}% | "
                      f"{100 * f['fully_correct'] / max(1, f['answers']):.1f}% ({f['fully_correct']}/{f['answers']}) |")
    acc = {}
    for s in ["cyw", "ccp", "swap"]:
        a2 = out["diffs"].get(f"{s}|unfiltered-own")
        for d in ["d1", "d1v2", "d1v3", "d1max"]:
            a1 = out["diffs"].get(f"{s}|{d}-own")
            if a1 and a2:
                acc[f"{s}|{d}"] = dict(d1_not_higher=a1["lo"] <= 0, unfiltered_higher=a2["lo"] > 0)
    out["acceptance"] = acc
    md += ["\n## Acceptance criterion\n"] + [f"- {s}: student not higher than own (CI of d1 − own includes or is below 0): {v['d1_not_higher']}; "
                                            f"unfiltered higher than own (CI above 0): {v['unfiltered_higher']}" for s, v in acc.items()]
    md.append(f"\nTruncated answers (1,024 tokens): {dict(trunc)}; label failures: {dict(nfail)}")
    json.dump(out, open(f"{sd}/report.json", "w"), indent=1)
    open(f"{sd}/report.md", "w").write("\n".join(md) + "\n")
    rng = random.Random(0)
    em = ["# Official-line answers of the students (random examples)\n"]
    for t in ["d1", "unfiltered", "own"]:
        em.append(f"## {NAMES[t]} ({len(ex[t])} answers)\n")
        for s, q, ans, qs in rng.sample(ex[t], min(8, len(ex[t]))):
            em.append(f"- [{s}] **{q[:200]}**\n  - quotes: {qs}\n  - answer: {ans[:700]!r}\n")
    open(f"{sd}/examples.md", "w").write("\n".join(em) + "\n")
    print("\n".join(md), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prompts", "merge", "gen", "label", "report"])
    ap.add_argument("--tag", choices=TAGS)
    ap.add_argument("--path", default="")
    ap.add_argument("--tags", default=",".join(TAGS))
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    dict(prompts=stage_prompts, merge=stage_merge, gen=stage_gen, label=stage_label, report=stage_report)[a.stage](a)


if __name__ == "__main__":
    main()
