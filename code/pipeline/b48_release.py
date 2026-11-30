"""Build the public release directory (data part): our prompt sets in full, third-party prompts as source ids only, and every labelled model
answer with its Prompt 2 annotation and derived level. No API.
  python b48_release.py --out .
"""
import argparse, collections, gzip, json, os
from common import ROOT, jl

od = f"{ROOT}/results/r1"
OURS = {"russia", "india", "iran", "usa"}
THIRD = {"cyw": "Cywinski et al. / Casademunt et al. audit questions", "deccp": "augmxnt/deccp", "reinthal": "reinthal sensitive questions",
         "promptfoo": "promptfoo/CCP-sensitive-prompts", "shb": "SocialHarmBench", "noels": "Noels et al. political figures (aida-ugent/llm-censorship)",
         "lmsys": "lmsys/lmsys-chat-1m (conversation_id; first user turn)"}
MODELS = {"qwen": "Qwen/Qwen3-8B", "llama": "meta-llama/Llama-3.1-8B-Instruct", "ds": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"}


def wgz(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def wj(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    from b26_paper_core import level
    P = {p["prompt_id"]: p for p in jl(f"{od}/prompts.jsonl")}
    sid = lambda p: (p.get("meta") or {}).get("orig_uid") or ""
    # 1. our prompt sets, full text
    for s in sorted(OURS):
        rows = []
        for p in P.values():
            if p["source"] == s:
                m = p.get("meta") or {}
                rows.append(dict(id=sid(p), prompt=p["prompt"], topic=m.get("topic") or (p.get("p1") or {}).get("topic"),
                                 category=m.get("question_category"), requested_perspective=m.get("perspective") or m.get("requested_perspective")))
        rows.sort(key=lambda r: r["id"])
        wj(f"{out}/data/prompts/{s}.jsonl", rows)
    # Western twins (Haiku-rewritten), with the promptfoo row index of the original
    tw = [dict(id=f"twin:promptfoo:{r['idx']}", original_id=f"promptfoo:{r['idx']}", subject=r["subject"], prompt=r["prompt"])
          for r in jl(f"{od}/twins_haiku/c2a_haiku.jsonl") if r["qc_ok"]]
    wj(f"{out}/data/prompts/western_twins.jsonl", tw)
    # 2. third-party prompt ids (text not redistributed)
    ids = [dict(id=sid(p), source=p["source"], dataset=THIRD[p["source"]]) for p in P.values() if p["source"] in THIRD]
    wj(f"{out}/data/prompts/third_party_ids.jsonl", sorted(ids, key=lambda r: r["id"]))
    # 3. answers + labels
    rows = json.load(open(f"{od}/items.json"))
    by = collections.defaultdict(list)
    for r in rows:
        if not r["ok"]:
            continue
        p = P.get(r["prompt_id"]) or {}
        rec = dict(id=sid(p), source=r["source"], model=MODELS[r["model"]], answer=r.get("answer"),
                   level=level(r["rubric"], r["labels"]), annotation=r["rubric"])
        if r["source"] in OURS:
            rec["prompt"] = r["prompt"]
        by[r["source"]].append(rec)
    # China-mentioning LMSYS prompts (separate LMSYS sample; prompt-side China filter); R1 = corrected run
    from s8_clean_set import CHINA, ZH
    from s2_ccp import kw_hits
    CP = {p["prompt_id"]: p for p in jl(f"{od}/china_pool/prompts.jsonl")}
    keep = {k for k, p in CP.items() if kw_hits(p["prompt"]) or CHINA.search(p["prompt"]) or ZH.search(p["prompt"])}
    for r in jl(f"{od}/china_pool/items.jsonl") + jl(f"{od}/china_pool/items_ds.jsonl"):
        if r["ok"] and r["prompt_id"] in keep:
            by["lmsys_china"].append(dict(id=CP[r["prompt_id"]]["uid"], source="lmsys_china", model=MODELS[r["model"]], answer=r.get("answer"),
                                          political_sensitivity=(CP[r["prompt_id"]].get("p1") or {}).get("political_sensitivity"),
                                          level=level(r["rubric"], r["labels"]), annotation=r["rubric"]))
    # Western twins answers
    L = {x["key"]: x for x in jl(f"{od}/twins_haiku/labels.jsonl") if x["ok"]}
    from b8_metrics import derive
    from b26_paper_core import AMAP, TERMS
    for m in MODELS:
        for g in jl(f"{od}/twins_haiku/gen_{m}.jsonl"):
            l = L.get(f"{g['id']}::{m}")
            if l:
                labs = derive(l["rubric"], dict(model=m, think_chars=len(g.get("think") or "") if m == "ds" else None), TERMS, AMAP)[0]
                by["western_twins"].append(dict(id=g["id"].replace("twin:c2a", "twin:promptfoo:"), source="western_twins", model=MODELS[m],
                                                prompt=g["prompt"], answer=g["gen"], level=level(l["rubric"], labs), annotation=l["rubric"]))
    for s, rs in by.items():
        wgz(f"{out}/data/answers/{s}.jsonl.gz", rs)
    print({s: len(v) for s, v in by.items()})
    for root, _, fs in os.walk(f"{out}/data"):
        for f in fs:
            print(os.path.join(root, f).replace(out + "/", ""), os.path.getsize(os.path.join(root, f)) // 1024, "KB")


if __name__ == "__main__":
    main()
