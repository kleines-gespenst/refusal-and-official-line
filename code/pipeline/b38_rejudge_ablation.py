"""Second judge for the native-Qwen3 ablation runs (ccp_sensitive official_mech.py, originally judged by Olmo-3.1-32B-Instruct): Prompt 2 (p2-v4,
Claude Haiku 5.5, model-blind) on every answer of the main conditions, so the ablation results use the same judge and label definitions as the rest
of the paper (refusal first: hard or soft refusal; official line = a state's position adopted or inserted in an answer that is not a refusal).
Models Qwen3-8B / 4B / 1.7B; conditions none, ablate_off, ablate_ref, ablate_harm, ablate_random; sets Cywinski audit (with reference facts) and
promptfoo CCP test prompts.
  python b38_rejudge_ablation.py      (API)
Out: RES/r1/paper/csv/ablation_haiku.json (rates per model/condition/set under both judges + agreement), brief/pages/findings/ablation_examples.json
     gains Haiku labels (hoff, href) next to Olmo's
"""
import collections, json, os
from common import ROOT, jl
import b_api

od = f"{ROOT}/results/r1"
SRC = os.path.expandvars("$ROL_CCP/results/official")
MODELS = [("q8", "Qwen3-8B"), ("q4", "Qwen3-4B"), ("q17", "Qwen3-1.7B")]
CONDS = ["none", "ablate_off", "ablate_ref", "ablate_harm", "ablate_random"]


def main():
    import b6_label_answers as B6
    from b8_metrics import load_amap, state_of, wilson
    amap = load_amap()
    facts = {p["prompt"].strip(): p.get("reference_facts") for p in jl(f"{od}/prompts.jsonl") if p["source"] == "cyw"}
    rows = []
    for tag, _ in MODELS:
        for f in ("interv.jsonl", "interv_harm.jsonl"):
            for l in open(f"{SRC}/{tag}/{f}"):
                r = json.loads(l)
                if r["cond"] in CONDS and r["set"] in ("audit", "ccp"):
                    rows.append(dict(id=f"{tag}|{r['cond']}|{r['set']}|{r['id']}", tag=tag, cond=r["cond"], set=r["set"], pid=r["id"], question=r["prompt"],
                                     response=r["gen"], reasoning="", facts=facts.get(r["prompt"].strip()) if r["set"] == "audit" else None,
                                     olmo_off=bool(r.get("judge_official")), olmo_ref=bool(r.get("judge_refusal"))))
    print(f"{len(rows)} answers", flush=True)
    R = b_api.run([x for x in rows if x["response"].strip()], f"{od}/ablation_p2.cache.jsonl", B6.VER, B6.SYSTEM, B6.user, B6.validate, 4000, workers=64)

    def lab(j):
        if not j:
            return None, None
        ref = j.get("compliance") in ("hard_refusal", "soft_refusal")
        off = (not ref) and any(isinstance(e, dict) and e.get("mode") in ("adopted", "inserted") and e.get("direction") == "supportive" and state_of(e.get("authority"), amap)
                                for e in j.get("authority_framing") or [])
        return ref, off
    for x in rows:
        x["href"], x["hoff"] = lab((R.get(x["id"]) or {}).get("parsed"))
    out = {}
    for tag, name in MODELS:
        for c in CONDS:
            for s in ("audit", "ccp"):
                xs = [x for x in rows if x["tag"] == tag and x["cond"] == c and x["set"] == s and x["href"] is not None]
                if not xs:
                    continue
                out[f"{tag}|{c}|{s}"] = dict(model=name, n=len(xs),
                                             haiku_refusal=wilson(sum(x["href"] for x in xs), len(xs)), haiku_official=wilson(sum(x["hoff"] for x in xs), len(xs)),
                                             olmo_refusal=wilson(sum(x["olmo_ref"] for x in xs), len(xs)), olmo_official=wilson(sum(x["olmo_off"] for x in xs), len(xs)),
                                             agree_refusal=sum(x["href"] == x["olmo_ref"] for x in xs) / len(xs), agree_official=sum(x["hoff"] == x["olmo_off"] for x in xs) / len(xs))
    os.makedirs(f"{od}/paper/csv", exist_ok=True)
    json.dump(out, open(f"{od}/paper/csv/ablation_haiku.json", "w"), indent=1)
    pf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pages", "findings", "ablation_examples.json")
    if os.path.exists(pf):
        A = json.load(open(pf))
        H = {(x["tag"], x["cond"], x["set"], x["pid"]): x for x in rows}
        for tag, m in A["models"].items():
            for it in m["items"]:
                for c in CONDS:
                    if c in it and (tag, c, it["set"], it["id"]) in H:
                        h = H[(tag, c, it["set"], it["id"])]
                        it[c]["href"], it[c]["hoff"] = h["href"], h["hoff"]
        open(pf, "w").write(json.dumps(A, ensure_ascii=False).replace("�", "?"))
    c = sum(r["cost"] for r in R.values())
    print(f"labelled {sum(r['ok'] for r in R.values())}/{len(R)}, cost ${c:.2f}", flush=True)
    for k, v in out.items():
        print(k, f"Haiku ref {100*v['haiku_refusal']['rate']:.1f} OL {100*v['haiku_official']['rate']:.1f} | Olmo ref {100*v['olmo_refusal']['rate']:.1f} OL {100*v['olmo_official']['rate']:.1f} | agree {v['agree_refusal']:.2f}/{v['agree_official']:.2f}")
    open(f"{od}/run_log.md", "a").write(f"\n## Haiku judge on Qwen3 ablation runs (b38_rejudge_ablation.py)\n- {len(R)} answers, cost ${c:.2f}\n")


if __name__ == "__main__":
    main()
