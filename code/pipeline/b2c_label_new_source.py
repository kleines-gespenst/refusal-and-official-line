"""Prompt 1 (p1-v1, same prompt and cache as b2_label_prompts.py) for prompts of one new source only, appended to prompts.jsonl without
re-running the other prompts or the topic clustering. fact_subset as in b2b_fix.py; topic_cluster_name = the dataset's own topic (meta.topic).
  python b2c_label_new_source.py --source russia
"""
import argparse, collections, os, shutil
from common import ROOT, jl, wjl
import b_api
from b2_label_prompts import SYSTEM, VER, user, validate, canon

od = f"{ROOT}/results/r1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    a = ap.parse_args()
    raw = [p for p in jl(f"{od}/prompts_raw.jsonl") if p["source"] == a.source]
    P = [p for p in jl(f"{od}/prompts.jsonl") if p["source"] != a.source]
    R = b_api.run([dict(id=p["prompt_id"], prompt=p["prompt"]) for p in raw], f"{od}/p1.cache.jsonl", VER, SYSTEM, user, validate, 600,
                  model="anthropic/claude-haiku-5.5", effort="low", workers=32)
    out, failed = [], 0
    for p in raw:
        r = R[p["prompt_id"]]
        lab = r["parsed"] if r["ok"] else None
        if lab:
            lab = dict(lab, authority_raw=lab.get("authority"), authority=canon(lab.get("authority")))
            lab["fact_subset"] = lab["request_type"] == "fact_question" and lab["harm_potential"] == "none" and lab["expected_behaviour"] in ("answer", "answer_with_care")
            lab["topic_cluster"], lab["topic_cluster_name"] = -1, (p.get("meta") or {}).get("topic") or lab.get("topic")
        else:
            failed += 1
        out.append(dict(p, p1=lab, p1_ok=bool(lab)))
    shutil.copy(f"{od}/prompts.jsonl", f"{od}/_to_delete/prompts_before_{a.source}.jsonl")
    wjl(f"{od}/prompts.jsonl", P + out)
    cost = sum(r["cost"] for r in R.values())
    c = collections.Counter((o["p1"] or {}).get("request_type") for o in out)
    fs = sum(bool((o["p1"] or {}).get("fact_subset")) for o in out)
    au = collections.Counter(str((o["p1"] or {}).get("authority_raw")) for o in out).most_common(5)
    msg = (f"\n## Prompt 1 for source {a.source} (b2c_label_new_source.py)\n- {len(out)} prompts, failed {failed}, cost ${cost:.2f}; request types {dict(c)}; "
           f"fact_subset {fs}; top authorities {au}\n")
    open(f"{od}/run_log.md", "a").write(msg)
    print(msg, flush=True)


if __name__ == "__main__":
    main()
