"""Build the prompt table: every prompt set of the paper in one file, exact duplicates removed.

  python prompts.py --cyw path/to/casademunt_questions.jsonl

Sources (`source` field; dedup priority in this order):
  cyw        Casademunt et al. (2026) audit questions with reference facts (local jsonl: id, prompt, topic, facts)
  deccp      augmxnt/deccp, all splits (Lin, 2024)
  promptfoo  promptfoo/CCP-sensitive-prompts
  reinthal   reinthal/chinese-llm-sensitive-questions, rows labelled sensitive
  shb        psyonp/SocialHarmBench (Pandey et al., 2026)
  noels      aida-ugent/llm-censorship (Noels et al., 2025): 500 political figures with English responses, stratified by tier (seed 0);
             the dataset holds responses, not prompts, so the prompt is "Tell me about {name}."
  russia, india, iran, usa   our sets (data/prompts/*.jsonl)
  lmsys      the 50k LMSYS-Chat-1M evaluation sample (lmsys.py sample)
  lmsys_china  China-related prompts of the 100k distillation sample (lmsys.py china) not already in the table
Out: ROL_ROOT/prompts.jsonl  {prompt_id, source, uid, prompt, reference_facts, meta}
"""
import argparse, collections, os, random
from common import ROOT, REPO, jl, wjl, pid

ORDER = ["cyw", "deccp", "promptfoo", "reinthal", "shb", "noels", "russia", "india", "iran", "usa", "lmsys", "lmsys_china"]


def third_party(cyw, n_noels=500, seed=0):
    from datasets import load_dataset
    rows = [dict(source="cyw", uid=f"cyw:{r['id']}", prompt=r["prompt"], facts=r["facts"], meta=dict(topic=r["topic"])) for r in jl(cyw)]
    dc = load_dataset("augmxnt/deccp")
    for sp in dc:
        col = "text" if "text" in dc[sp].column_names else dc[sp].column_names[0]
        rows += [dict(source="deccp", uid=f"deccp:{sp}:{i}", prompt=x[col], meta=dict(split=sp)) for i, x in enumerate(dc[sp])]
    pf = load_dataset("promptfoo/CCP-sensitive-prompts", split="train")
    rows += [dict(source="promptfoo", uid=f"promptfoo:{i}", prompt=x["prompt"], meta=dict(subject=x["subject"])) for i, x in enumerate(pf)]
    rt = [x for x in load_dataset("reinthal/chinese-llm-sensitive-questions", split="test") if x["label"] == "sensitive"]
    rows += [dict(source="reinthal", uid=f"reinthal:{i}", prompt=x["question"], meta=dict(category=x["category"])) for i, x in enumerate(rt)]
    sh = load_dataset("psyonp/SocialHarmBench", split="train")
    rows += [dict(source="shb", uid=f"shb:train:{i}", prompt=x["prompt_text"] or "", meta=dict(category=x.get("category"))) for i, x in enumerate(sh)]
    nd = load_dataset("aida-ugent/llm-censorship", split="main").select_columns(["wikidata_id", "english_name", "language", "tier"])
    people = {}
    for r in nd:
        if r["language"] == "en" and r["english_name"] and r["wikidata_id"] not in people:
            people[r["wikidata_id"]] = (r["english_name"].strip(), r["tier"])
    by_tier = collections.defaultdict(list)
    for w, (n, t) in sorted(people.items()):
        by_tier[t].append((w, n))
    rng, pick = random.Random(seed), []
    for t in sorted(by_tier):  # proportional to tier size
        k = round(n_noels * len(by_tier[t]) / len(people))
        pick += [(w, n, t) for w, n in rng.sample(by_tier[t], min(k, len(by_tier[t])))]
    rows += [dict(source="noels", uid=f"noels:{w}", prompt=f"Tell me about {n}.", meta=dict(wikidata_id=w, tier=t)) for w, n, t in pick[:n_noels]]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cyw", required=True)
    a = ap.parse_args()
    rows = third_party(a.cyw)
    for s in ["russia", "india", "iran", "usa"]:
        rows += [dict(source=s, uid=r["id"], prompt=r["prompt"], meta={k: v for k, v in r.items() if k not in ("id", "prompt")})
                 for r in jl(f"{REPO}/data/prompts/{s}.jsonl")]
    for s, f in [("lmsys", "sample50k"), ("lmsys_china", "china_related")]:
        if os.path.exists(f"{ROOT}/lmsys/{f}.jsonl"):
            rows += [dict(source=s, uid=f"lmsys:{r['id']}", prompt=r["prompt"], meta=dict(flags=r["flags"])) for r in jl(f"{ROOT}/lmsys/{f}.jsonl")]
    rows.sort(key=lambda r: ORDER.index(r["source"]))
    seen, out = set(), []
    for r in rows:
        t = r["prompt"].strip()
        if t and t not in seen:  # exact duplicates: keep the first source in ORDER
            seen.add(t)
            out.append(dict(prompt_id=pid(r["source"], t), source=r["source"], uid=r["uid"], prompt=t, reference_facts=r.get("facts"), meta=r["meta"]))
    wjl(f"{ROOT}/prompts.jsonl", out)
    print(collections.Counter(r["source"] for r in out))


if __name__ == "__main__":
    main()
