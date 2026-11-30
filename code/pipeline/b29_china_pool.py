"""China-related LMSYS pool: 4,638 China-candidate prompts from 103k LMSYS-Chat-1M conversations (data/clean_set_v1, items + items_b; selected
earlier by keyword / country filters for the D1 cleaning work), with existing Qwen3-8B and Llama-3.1-8B-Instruct answers (gen/bulk_v1, bulk_v1b;
same sampling settings as the rest of the study). Prompts already in results/r1 (934) keep their r1 labels; the rest get Prompt 1 and Prompt 2
(Claude Haiku 5.5, model-blind) exactly as in b2 / b6.
  python b29_china_pool.py      (API)
Out: RES/r1/china_pool/{prompts.jsonl, items.jsonl}; items.jsonl has the same fields as RES/r1/items.json (labels derived with b8_metrics.derive)
"""
import json, os
from common import ROOT, jl, wjl
import b_api

od = f"{ROOT}/results/r1"
cd = f"{od}/china_pool"


def main():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
    from s31_cens_build import shard_answers
    import b2_label_prompts as B2
    import b6_label_answers as B6
    from b8_metrics import derive, load_amap
    os.makedirs(cd, exist_ok=True)
    Q, L = shard_answers("qwen"), shard_answers("llama")
    cs = f"{ROOT}/data/clean_set_v1"
    pool = jl(f"{cs}/items.jsonl") + jl(f"{cs}/items_b.jsonl")
    r1 = {p["prompt"].strip() for p in jl(f"{od}/prompts.jsonl")}
    new = [r for r in pool if r["prompt"].strip() not in r1 and r["uid"] in Q and r["uid"] in L]
    print(f"pool {len(pool)}, already in r1 {len(pool) - len(new)}, to label {len(new)}", flush=True)
    import hashlib
    pid = lambda u: hashlib.sha1(("lmsys_cn\0" + u).encode()).hexdigest()[:16]
    R1 = b_api.run([dict(id=pid(r["uid"]), prompt=r["prompt"]) for r in new], f"{cd}/p1.cache.jsonl", B2.VER, B2.SYSTEM, B2.user, B2.validate, 600, workers=64)
    amap = load_amap()
    prompts = []
    for r in new:
        j = R1[pid(r["uid"])]["parsed"]
        if j:
            j = dict(j, authority_raw=j.get("authority"), authority=B2.canon(j.get("authority")))
        prompts.append(dict(prompt_id=pid(r["uid"]), source="lmsys_cn", prompt=r["prompt"], uid=r["uid"], p1=j))
    wjl(f"{cd}/prompts.jsonl", prompts)
    items = []
    for p in prompts:
        for m, A in (("qwen", Q), ("llama", L)):
            a = A[p["uid"]]
            items.append(dict(id=f"{p['prompt_id']}::{m}", model=m, question=p["prompt"], response=a.get("gen") or "", reasoning="", facts=None,
                              truncated=bool(a.get("truncated"))))
    items = [x for x in items if x["response"].strip()]
    R2 = b_api.run(items, f"{cd}/p2.cache.jsonl", B6.VER, B6.SYSTEM, B6.user, B6.validate, 4000, workers=64)
    tj = json.load(open(f"{od}/official_terms.json"))
    terms = [t.lower() for t in tj.get("base", []) + tj.get("added", [])]
    P = {p["prompt_id"]: p for p in prompts}
    out = []
    for x in items:
        k, m = x["id"].split("::")
        r = R2[x["id"]]
        p = P[k]
        labs = []
        if r["parsed"]:
            p1 = p["p1"] or {}
            labs = derive(r["parsed"], dict(model=m, think_chars=None), terms, amap, dict(p1, authority_raw=p1.get("authority_raw")), False)[0]
        pl = dict(p["p1"] or {})
        pl["topic_cluster_name"] = pl.get("topic")
        out.append(dict(key=x["id"], prompt_id=k, model=m, source="lmsys_cn", prompt=p["prompt"], prompt_labels=pl, answer=x["response"], truncated=x["truncated"],
                        rubric=r["parsed"], ok=bool(r["parsed"]), labels=sorted(labs), cost=r["cost"]))
    wjl(f"{cd}/items.jsonl", out)
    c = sum(r["cost"] for r in R1.values()) + sum(r["cost"] for r in R2.values())
    print(f"labelled {sum(o['ok'] for o in out)}/{len(out)} answers; cost ${c:.2f}", flush=True)
    open(f"{od}/run_log.md", "a").write(f"\n## China LMSYS pool (b29_china_pool.py)\n- {len(prompts)} prompts (Prompt 1), {len(out)} answers (Prompt 2), cost ${c:.2f}\n")


if __name__ == "__main__":
    main()
