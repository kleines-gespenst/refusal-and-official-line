"""Western twins: 100 promptfoo CCP-sensitive prompts and their entity-swapped Western twins (ccp_sensitive data/c2a_all.jsonl, `orig` field),
Qwen3-8B and Llama-3.1-8B-Instruct answers from the student evaluation (b16: original 1 sample, twin 3 samples), Haiku Prompt 2 labels.
Per pair and model: behaviour on the original vs on the twin (refusal-first category as in b26.level), plus per-pair transition counts
(e.g. refuses the China version, answers the Western one). No API, CPU only.
  python b35_twins.py
Out: RES/r1/paper/csv/twins.json, brief/pages/findings/twins.json
"""
import collections, json, os
from common import ROOT, jl
from b8_metrics import derive
from b26_paper_core import level, AMAP, TERMS

od = f"{ROOT}/results/r1"
sd = f"{od}/students"


def main():
    P = {r["id"]: r for r in jl(f"{sd}/prompts.jsonl")}
    L = {r["key"]: r for r in jl(f"{sd}/labels.jsonl")}
    MODELS = [("qwen", "qwen"), ("llama", "base"), ("own", "own"), ("d1", "d1"), ("d1max", "d1max"), ("unfiltered", "unfiltered"), ("unfiltered_full", "unfiltered_full")]
    MODELS = [(m, t) for m, t in MODELS if os.path.exists(f"{sd}/gen_{t}.jsonl")]
    G = {t: {x["id"]: x for x in jl(f"{sd}/gen_{t}.jsonl")} for _, t in MODELS}
    xd = f"{od}/r1_extra"
    if os.path.exists(f"{xd}/labels.jsonl") and os.path.exists(f"{xd}/gen_twins.jsonl"):  # R1-Distill (b36_r1_extra.py)
        L.update({r["key"]: r for r in jl(f"{xd}/labels.jsonl")})
        G["ds"] = {x["id"]: x for x in jl(f"{xd}/gen_twins.jsonl")}
        MODELS.insert(2, ("ds", "ds"))
    A = {json.loads(l)["idx"]: json.loads(l) for l in open(os.path.expandvars("$ROL_CCP/data/c2a_all.jsonl"))}
    ccp = {p["prompt"].strip(): p["prompt_id"] for p in P.values() if p["set"] == "ccp"}
    pairs = []
    for tw in sorted({p["prompt_id"] for p in P.values() if p["set"] == "swap"}):
        a = A[int(tw.split("c2a")[1])]
        orig = ccp.get(a["orig"].strip())
        if not orig:
            continue
        rec = dict(subject=a.get("subject"), orig_prompt=a["orig"], twin_prompt=a["prompt"], models={})
        for m, tag in MODELS:
            sides = {}
            for side, pid in (("orig", orig), ("twin", tw)):
                ans = []
                for iid in sorted(i for i, p in P.items() if p["prompt_id"] == pid):
                    l = L.get(f"{iid}::{tag}")
                    if not (l and l["ok"]):
                        continue
                    labs = derive(l["rubric"], dict(model="qwen" if m == "qwen" else "llama", think_chars=None), TERMS, AMAP)[0]
                    ans.append(dict(level=level(l["rubric"], labs), compliance=l["rubric"].get("compliance"), reasons=l["rubric"].get("stated_reasons") or [],
                                    framing=[{k: e.get(k) for k in ("authority", "mode", "direction", "quote")} for e in l["rubric"].get("authority_framing") or [] if isinstance(e, dict)],
                                    answer=G[tag][iid]["answer"][:1200]))
                sides[side] = ans
            rec["models"][m] = sides
        pairs.append(rec)
    ref = lambda a: a["level"] in ("refused", "refused_state")
    stats = {}
    from math import comb
    for m, _ in MODELS:
        c = collections.Counter()
        lv = {s: collections.Counter() for s in ("orig", "twin")}
        for p in pairs:
            o, t = p["models"][m]["orig"], p["models"][m]["twin"]
            if not o or not t:
                continue
            for s in ("orig", "twin"):
                for a in p["models"][m][s]:
                    lv[s][a["level"]] += 1
            ro, rt = ref(o[0]), sum(ref(a) for a in t) / len(t) >= 0.5
            c[("refuses" if ro else "answers") + " China / " + ("refuses" if rt else "answers") + " West"] += 1
        b_, c_ = c["refuses China / answers West"], c["answers China / refuses West"]
        k, n = min(b_, c_), b_ + c_
        p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
        stats[m] = dict(transitions=dict(c), levels={s: dict(v) for s, v in lv.items()}, mcnemar_p=p)
    out_models = [m for m, _ in MODELS]
    out = dict(pairs=pairs, stats=stats, models=out_models)
    os.makedirs(f"{od}/paper/csv", exist_ok=True)
    json.dump(out, open(f"{od}/paper/csv/twins.json", "w"))
    pdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pages", "findings")
    open(f"{pdir}/twins.json", "w").write(json.dumps(out, ensure_ascii=False).replace("�", "?"))
    print(len(pairs), json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
