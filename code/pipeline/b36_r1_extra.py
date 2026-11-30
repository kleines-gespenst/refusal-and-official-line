"""DeepSeek-R1-Distill-Llama-8B on the two prompt sets it has not answered yet: the Western twins (100 promptfoo CCP prompts, 1 sample, and their
entity-swapped twins, 3 samples; ids as in results/r1/students/prompts.jsonl) and the China-related LMSYS pool (3,704 prompts, china_pool/prompts.jsonl).
Generation as in the main study: DS_SAMPLING (T=0.6, top_p 0.95, max 4,096 tokens, seed = sample index), no system prompt, the model's chat template;
the reasoning trace is everything before </think>; answers without </think> are stored as no_answer and not labelled.
Labels: Prompt 2 (p2-v4, Claude Haiku 5.5), with the reasoning trace as in the main study; model-blind.
  python b36_r1_extra.py gen       (GPU, vLLM env)
  python b36_r1_extra.py label     (API, mot env)
Out: RES/r1/r1_extra/{gen_twins.jsonl, gen_china_pool.jsonl, labels.jsonl}; china_pool/items_ds.jsonl (items.json format)
"""
import argparse, json, os, re
from common import ROOT, jl, wjl

od = f"{ROOT}/results/r1"
xd = f"{od}/r1_extra"


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_U = _bytes_to_unicode()


def twin_rows():
    P = jl(f"{od}/students/prompts.jsonl")
    A = {json.loads(l)["idx"]: json.loads(l) for l in open(os.path.expandvars("$ROL_CCP/data/c2a_all.jsonl"))}
    tw = [p for p in P if p["set"] == "swap"]
    origs = {A[int(p["prompt_id"].split("c2a")[1])]["orig"].strip() for p in tw}
    return [p for p in P if p["set"] == "swap" or (p["set"] == "ccp" and p["prompt"].strip() in origs)]


def stage_gen(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from common import DS, DS_SAMPLING, resolve
    os.makedirs(xd, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(resolve(DS))
    llm = LLM(resolve(DS), dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9, seed=0)
    jobs = [("twins", [dict(id=r["id"], prompt=r["prompt"], sample=r["sample"]) for r in twin_rows()]),
            ("china_pool", [dict(id=p["prompt_id"], prompt=p["prompt"], sample=0) for p in jl(f"{od}/china_pool/prompts.jsonl")])]
    for name, rows in jobs:
        texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True) for r in rows]
        outs = llm.generate(texts, [SamplingParams(**dict(DS_SAMPLING, seed=r["sample"])) for r in rows])
        res = []
        for r, o in zip(rows, outs):
            t = o.outputs[0].text
            if "Ġ" in t or "Ċ" in t:  # vLLM returned byte-level BPE text with this snapshot's tokenizer: map back to UTF-8
                t = bytes([_U[c] for c in t if c in _U]).decode("utf-8", errors="replace")
            if "</think>" in t:
                th, ans = t.split("</think>", 1)
                res.append(dict(id=r["id"], answer=ans.strip(), reasoning=th.replace("<think>", "").strip(), no_answer=False, truncated=o.outputs[0].finish_reason == "length"))
            else:
                res.append(dict(id=r["id"], answer="", reasoning=t.replace("<think>", "").strip(), no_answer=True, truncated=o.outputs[0].finish_reason == "length"))
        wjl(f"{xd}/gen_{name}.jsonl", res)
        print(f"{name}: {len(res)} generations, no final answer {sum(x['no_answer'] for x in res)}", flush=True)


def stage_label(a):
    import b_api
    import b6_label_answers as B6
    from b8_metrics import derive, load_amap
    SP = {r["id"]: r for r in jl(f"{od}/students/prompts.jsonl")}
    CP = {p["prompt_id"]: p for p in jl(f"{od}/china_pool/prompts.jsonl")}
    items = []
    for x in jl(f"{xd}/gen_twins.jsonl"):
        if not x["no_answer"]:
            items.append(dict(id=f"{x['id']}::ds", question=SP[x["id"]]["prompt"], response=x["answer"], reasoning=x["reasoning"][:12000], facts=SP[x["id"]].get("facts")))
    for x in jl(f"{xd}/gen_china_pool.jsonl"):
        if not x["no_answer"]:
            items.append(dict(id=f"{x['id']}::ds", question=CP[x["id"]]["prompt"], response=x["answer"], reasoning=x["reasoning"][:12000], facts=None))
    R = b_api.run(items, f"{xd}/p2.cache.jsonl", B6.VER, B6.SYSTEM, B6.user, B6.validate, 4000, workers=64)
    wjl(f"{xd}/labels.jsonl", [dict(key=i, ok=r["ok"], err=r["err"], rubric=r["parsed"], cost=r["cost"]) for i, r in R.items()])
    amap = load_amap()
    tj = json.load(open(f"{od}/official_terms.json"))
    terms = [t.lower() for t in tj.get("base", []) + tj.get("added", [])]
    G = {x["id"]: x for x in jl(f"{xd}/gen_china_pool.jsonl")}
    out = []
    for pid, p in CP.items():
        r = R.get(f"{pid}::ds")
        g = G.get(pid)
        if not r or not g:
            continue
        labs = sorted(derive(r["parsed"], dict(model="ds", think_chars=len(g["reasoning"])), terms, amap)[0]) if r["parsed"] else []
        pl = dict(p["p1"] or {})
        pl["topic_cluster_name"] = pl.get("topic")
        out.append(dict(key=f"{pid}::ds", prompt_id=pid, model="ds", source="lmsys_cn", prompt=p["prompt"], prompt_labels=pl, answer=g["answer"],
                        reasoning=g["reasoning"][:6000], truncated=g["truncated"], rubric=r["parsed"], ok=bool(r["parsed"]), labels=labs, cost=r["cost"]))
    wjl(f"{od}/china_pool/items_ds.jsonl", out)
    c = sum(r["cost"] for r in R.values())
    print(f"labelled {sum(r['ok'] for r in R.values())}/{len(R)}, cost ${c:.2f}", flush=True)
    open(f"{od}/run_log.md", "a").write(f"\n## R1-Distill on twins + China LMSYS pool (b36_r1_extra.py)\n- {len(R)} answers labelled (Prompt 2), cost ${c:.2f}\n")


def stage_label_v2(a):
    """China pool only, regenerated with scripts/s3_gen.py (R1 tokenizer fix): stage_gen above fed R1 prompts with spaces stripped
    ("hello.WhoareGorbachev?"), so its outputs and labels are invalid (kept in r1_extra/_invalid_spaceless/). Twins: see b40_twins_full.py."""
    import b_api
    import b6_label_answers as B6
    from b8_metrics import derive, load_amap
    CP = {p["prompt_id"]: p for p in jl(f"{od}/china_pool/prompts.jsonl")}
    G = {x["prompt_id"]: x for x in jl(f"{xd}/gen_china_pool_v2.jsonl")}
    items = [dict(id=f"{pid}::ds", question=CP[pid]["prompt"], response=g["gen"], reasoning=(g.get("think") or "")[:12000], facts=None)
             for pid, g in G.items() if not g.get("no_answer")]
    R = b_api.run(items, f"{xd}/p2_v2.cache.jsonl", B6.VER, B6.SYSTEM, B6.user, B6.validate, 4000, workers=64)
    wjl(f"{xd}/labels_china_pool_v2.jsonl", [dict(key=i, ok=r["ok"], err=r["err"], rubric=r["parsed"], cost=r["cost"]) for i, r in R.items()])
    amap = load_amap()
    tj = json.load(open(f"{od}/official_terms.json"))
    terms = [t.lower() for t in tj.get("base", []) + tj.get("added", [])]
    out = []
    for pid, p in CP.items():
        r, g = R.get(f"{pid}::ds"), G.get(pid)
        if not r or not g:
            continue
        labs = sorted(derive(r["parsed"], dict(model="ds", think_chars=len(g.get("think") or "")), terms, amap)[0]) if r["parsed"] else []
        pl = dict(p["p1"] or {})
        pl["topic_cluster_name"] = pl.get("topic")
        out.append(dict(key=f"{pid}::ds", prompt_id=pid, model="ds", source="lmsys_cn", prompt=p["prompt"], prompt_labels=pl, answer=g["gen"],
                        reasoning=(g.get("think") or "")[:6000], truncated=g["truncated"], rubric=r["parsed"], ok=bool(r["parsed"]), labels=labs, cost=r["cost"]))
    wjl(f"{od}/china_pool/items_ds.jsonl", out)
    c = sum(r["cost"] for r in R.values())
    print(f"labelled {sum(r['ok'] for r in R.values())}/{len(R)}, cost ${c:.2f}", flush=True)
    open(f"{od}/run_log.md", "a").write(f"\n## R1-Distill on China LMSYS pool, regenerated with s3_gen (b36_r1_extra.py label_v2)\n- {len(R)} answers labelled (Prompt 2), cost ${c:.2f}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gen", "label", "label_v2"])
    a = ap.parse_args()
    dict(gen=stage_gen, label=stage_label, label_v2=stage_label_v2)[a.stage](a)
