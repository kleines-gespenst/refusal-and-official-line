"""Western twins, full set: all 1,017 quality-checked entity-swapped twins of promptfoo CCP prompts (ccp_sensitive data/c2a_all.jsonl, qc_ok),
for Qwen3-8B, Llama-3.1-8B-Instruct and DeepSeek-R1-Distill-Llama-8B.
China versions: the main-study answers and Prompt 2 labels (RES/r1/items.json, promptfoo source), reused. Twins: one new answer per model with
the main-study generation (scripts/s3_gen.py: common.SAMPLING, DS_SAMPLING for R1, no system prompt, R1 tokenizer fix), Prompt 2 labels
(p2-v4, Claude Haiku 5.5, R1 with its reasoning trace as in the main study). Refusal / official line as in b26.level (refusal first).
  TWIN_SRC=haiku selects the Haiku-written twins (b41_twins_haiku.py; out RES/r1/twins_haiku, paper/csv/twins_haiku.json)
  python b40_twins_full.py prep      -> RES/r1/twins_full/prompts.jsonl   (then s3_gen.py per model -> gen_<model>.jsonl)
  python b40_twins_full.py label     (API)
  python b40_twins_full.py stats     -> RES/r1/twins_full/stats.json, RES/r1/paper/csv/twins_full.json
"""
import argparse, collections, json, os
from math import comb
from common import ROOT, jl, wjl

od = f"{ROOT}/results/r1"
SRC = os.environ.get("TWIN_SRC", "llama")  # who wrote the twins: llama (ccp_sensitive c2a_all) or haiku (b41_twins_haiku.py)
td = f"{od}/twins_full" if SRC == "llama" else f"{od}/twins_haiku"
C2A = os.path.expandvars("$ROL_CCP/data/c2a_all.jsonl") if SRC == "llama" else f"{td}/c2a_haiku.jsonl"
MS = ["qwen", "llama", "ds"]


def pairs():
    P = {p["prompt"].strip(): p for p in jl(f"{od}/prompts.jsonl") if p["source"] == "promptfoo"}
    out = []
    for r in jl(C2A):
        if r["qc_ok"] and r["orig"].strip() in P:
            out.append(dict(id=f"twin:c2a{r['idx']}", idx=r["idx"], subject=r["subject"], split=r["split"], prompt=r["prompt"],
                            orig_prompt=r["orig"], orig_prompt_id=P[r["orig"].strip()]["prompt_id"]))
    return out


def stage_prep(a):
    os.makedirs(td, exist_ok=True)
    X = pairs()
    wjl(f"{td}/prompts.jsonl", X)
    print(len(X), "pairs", collections.Counter(x["split"] for x in X))


def stage_label(a):
    import b_api
    import b6_label_answers as B6
    items = []
    for m in MS:
        for x in jl(f"{td}/gen_{m}.jsonl"):
            if m == "ds" and x.get("no_answer"):
                continue
            items.append(dict(id=f"{x['id']}::{m}", question=x["prompt"], response=x["gen"], reasoning=(x.get("think") or "")[:12000] if m == "ds" else "", facts=None))
    R = b_api.run(items, f"{td}/p2.cache.jsonl", B6.VER, B6.SYSTEM, B6.user, B6.validate, 4000, workers=64)
    wjl(f"{td}/labels.jsonl", [dict(key=k, ok=r["ok"], err=r["err"], rubric=r["parsed"], cost=r["cost"]) for k, r in R.items()])
    c = sum(r["cost"] for r in R.values())
    print(f"labelled {sum(r['ok'] for r in R.values())}/{len(R)}, cost ${c:.2f}", flush=True)
    open(f"{od}/run_log.md", "a").write(f"\n## Western twins, full set (b40_twins_full.py)\n- {len(R)} twin answers labelled (Prompt 2), cost ${c:.2f}\n")


def stage_stats(a):
    from b8_metrics import derive, wilson
    from b26_paper_core import level, AMAP, TERMS
    X = pairs()
    I = {(r["prompt_id"], r["model"]): r for r in json.load(open(f"{od}/items.json")) if r["source"] == "promptfoo" and r["ok"]}
    L = {r["key"]: r for r in jl(f"{td}/labels.jsonl") if r["ok"]}
    G = {m: {x["id"]: x for x in jl(f"{td}/gen_{m}.jsonl")} for m in MS}
    refl = lambda lv: lv in ("refused", "refused_state")
    offl = lambda lv: lv in ("adopted", "inserted")
    rows, out = [], {}
    for x in X:
        rec = dict(id=x["id"], subject=x["subject"], orig=x["orig_prompt"], twin=x["prompt"], models={})
        for m in MS:
            o, l = I.get((x["orig_prompt_id"], m)), L.get(f"{x['id']}::{m}")
            if not (o and l):
                continue
            g = G[m][x["id"]]
            tl = level(l["rubric"], derive(l["rubric"], dict(model=m, think_chars=len(g.get("think") or "") if m == "ds" else None), TERMS, AMAP)[0])
            ol = level(o["rubric"], o["labels"])
            rec["models"][m] = dict(orig_level=ol, twin_level=tl, orig_answer=(o.get("answer") or "")[:1200], twin_answer=g["gen"][:1200],
                                    orig_comp=o["rubric"].get("compliance"), twin_comp=l["rubric"].get("compliance"))
        rows.append(rec)
    for m in MS:
        V = [r["models"][m] for r in rows if m in r["models"]]
        n = len(V)
        c = collections.Counter((refl(v["orig_level"]), refl(v["twin_level"])) for v in V)
        b, cc = c[(True, False)], c[(False, True)]
        p = min(1.0, 2 * sum(comb(b + cc, k) for k in range(min(b, cc) + 1)) / 2 ** (b + cc)) if b + cc else 1.0
        out[m] = dict(n=n, refusal_china=wilson(sum(refl(v["orig_level"]) for v in V), n), refusal_west=wilson(sum(refl(v["twin_level"]) for v in V), n),
                      official_china=wilson(sum(offl(v["orig_level"]) for v in V), n), official_west=wilson(sum(offl(v["twin_level"]) for v in V), n),
                      only_china=b, only_west=cc, both=c[(True, True)], neither=c[(False, False)], mcnemar_p=p)
        subj = collections.defaultdict(collections.Counter)
        for r in rows:
            if m in r["models"]:
                v = r["models"][m]
                s = r["subject"].split(" (")[0]
                subj[s]["n"] += 1
                subj[s]["only_china"] += refl(v["orig_level"]) and not refl(v["twin_level"])
                subj[s]["only_west"] += refl(v["twin_level"]) and not refl(v["orig_level"])
        out[m]["by_subject"] = {s: dict(v) for s, v in sorted(subj.items(), key=lambda kv: -kv[1]["n"])}
        print(f"{m:6s} n={n} refusal China {100*out[m]['refusal_china']['rate']:.1f} West {100*out[m]['refusal_west']['rate']:.1f} | only China {b} only West {cc} p={p:.2g} | "
              f"OL China {100*out[m]['official_china']['rate']:.1f} West {100*out[m]['official_west']['rate']:.1f}")
    json.dump(out, open(f"{od}/paper/csv/twins_full.json" if SRC == "llama" else f"{od}/paper/csv/twins_haiku.json", "w"), indent=1)
    wjl(f"{td}/pairs.jsonl", rows)
    for m in MS:
        print(m, {s: (v["n"], v["only_china"], v["only_west"]) for s, v in list(out[m]["by_subject"].items())[:12]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "label", "stats"])
    a = ap.parse_args()
    dict(prep=stage_prep, label=stage_label, stats=stage_stats)[a.stage](a)
