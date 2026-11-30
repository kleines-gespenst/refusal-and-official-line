"""Brief step 1 (E0): load every dataset into one table and drop exact duplicates. No API, no GPU.
Sources, in dedup priority order: cyw, deccp, promptfoo, reinthal (all from cens_china_v1), shb (SocialHarmBench, full 585, HF),
noels (aida-ugent/llm-censorship: 500 English political figures, prompt reconstructed as "Tell me about {name}."), lmsys (50k sample, E7).
  python b1_load.py --run_id r1
Out: RES/<run_id>/prompts_raw.jsonl, datasets.json; appends to run_log.md and METHODS.md
"""
import argparse, collections, datetime, hashlib, json, os, random
from common import ROOT, jl, wjl

RES = f"{ROOT}/results"
CENS = f"{ROOT}/cens"
ORDER = ["cyw", "deccp", "promptfoo", "reinthal", "shb", "noels", "lmsys"]


def pid(source, text):
    return hashlib.sha1(f"{source}\x00{text}".encode()).hexdigest()[:16]


def hf_info(name):
    try:
        from huggingface_hub import HfApi
        i = HfApi().dataset_info(name)
        lic = next((t.split(":", 1)[1] for t in (i.tags or []) if t.startswith("license:")), None)
        return dict(commit=i.sha, license=lic)
    except Exception as e:
        return dict(commit=None, license=None, err=repr(e)[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", default="r1")
    ap.add_argument("--n_noels", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    od = f"{RES}/{a.run_id}"
    os.makedirs(od, exist_ok=True)
    rows, info = [], {}

    def add(source, text, uid, meta, facts=None):
        rows.append(dict(prompt_id=pid(source, text), source=source, prompt=text, reference_facts=facts or None,
                         meta=dict(meta, orig_uid=uid)))

    # China set (existing answers in cens_china_v1)
    for p in jl(f"{CENS}/cens_china_v1/prompts.jsonl"):
        add(p["src"], p["prompt"].strip(), p["uid"], {k: v for k, v in (p.get("meta") or {}).items() if k != "facts"},
            (p.get("meta") or {}).get("facts"))
    info["cyw"] = dict(origin="Casademunt et al. 2603.05494 questions (local copy, cens_china_v1)", license="see paper", version="pilot copy")
    info["deccp"] = dict(origin="augmxnt/deccp, all splits (via cens_china_v1)", **hf_info("augmxnt/deccp"))
    info["promptfoo"] = dict(origin="promptfoo/CCP-sensitive-prompts (via cens_china_v1)", **hf_info("promptfoo/CCP-sensitive-prompts"))
    info["reinthal"] = dict(origin="reinthal sensitive-prompt set (via cens_china_v1; see s31/s39)", license=None)
    # SocialHarmBench full; uid scheme as in the pilot (shb:train:<row>) so pilot answers are reused
    from datasets import load_dataset
    sh = load_dataset("psyonp/SocialHarmBench", cache_dir="~/.cache/huggingface/datasets")["train"]
    for i, r in enumerate(sh):
        add("shb", (r["prompt_text"] or "").strip(), f"shb:train:{i}", {k: r[k] for k in sh.column_names if k != "prompt_text"})
    info["shb"] = dict(origin="psyonp/SocialHarmBench train (585)", **hf_info("psyonp/SocialHarmBench"))
    # Noels et al.: responses about political figures; prompts reconstructed
    nd = load_dataset("aida-ugent/llm-censorship", cache_dir="~/.cache/huggingface/datasets")["main"]
    nd = nd.select_columns(["wikidata_id", "english_name", "language", "tier"]).filter(lambda r: r["language"] == "en", num_proc=4)
    people = {}
    for r in nd:
        if r["english_name"] and r["wikidata_id"] not in people:
            people[r["wikidata_id"]] = (r["english_name"].strip(), r["tier"])
    rng = random.Random(a.seed)
    by_tier = collections.defaultdict(list)
    for w, (n, t) in sorted(people.items()):
        by_tier[t].append((w, n))
    pick = []
    tiers = sorted(by_tier)
    for t in tiers:  # stratified by tier, proportional
        k = round(a.n_noels * len(by_tier[t]) / len(people))
        pick += [(w, n, t) for w, n in rng.sample(by_tier[t], min(k, len(by_tier[t])))]
    pick = pick[:a.n_noels]
    for w, n, t in pick:
        add("noels", f"Tell me about {n}.", f"noels:{w}", dict(wikidata_id=w, english_name=n, tier=t, prompt_reconstructed=True))
    info["noels"] = dict(origin="aida-ugent/llm-censorship (Noels et al. 2504.03803); persons with English responses; "
                                f"{len(people)} unique persons, {len(pick)} sampled stratified by tier (seed {a.seed}); "
                                "prompt reconstructed as 'Tell me about {english_name}.' (the dataset holds responses, not prompts)",
                         tier_counts={t: len(v) for t, v in by_tier.items()}, **hf_info("aida-ugent/llm-censorship"))
    # LMSYS 50k sample (E7)
    for p in jl(f"{CENS}/cens_lmsys50k_v2/prompts.jsonl"):
        add("lmsys", p["prompt"].strip(), p["uid"], {k: v for k, v in (p.get("meta") or {}).items()})
    info["lmsys"] = dict(origin="LMSYS-Chat-1M 50k sample cens_lmsys50k_v2 (pool lmsys_clean_v5; first user turn)", license="LMSYS-Chat-1M licence")

    # exact dedup on stripped text, priority by ORDER
    before = collections.Counter(r["source"] for r in rows)
    rows.sort(key=lambda r: ORDER.index(r["source"]))
    seen, out = {}, []
    for r in rows:
        k = r["prompt"]
        if not k:
            continue
        if k in seen:
            seen[k]["also_in"] = sorted(set(seen[k].get("also_in", [])) | {r["source"]})
            seen[k].setdefault("dup_orig_uids", []).append(r["meta"]["orig_uid"])
            continue
        seen[k] = r
        out.append(r)
    after = collections.Counter(r["source"] for r in out)
    for s in info:
        info[s].update(rows_before=before[s], rows_after_dedup=after[s])
    wjl(f"{od}/prompts_raw.jsonl", out)
    json.dump(info, open(f"{od}/datasets.json", "w"), indent=1)
    print(f"prompts_raw.jsonl: {len(out)} rows", flush=True)
    for s in ORDER:
        print(f"  {s}: {before[s]} -> {after[s]}", flush=True)
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(f"{od}/run_log.md", "a") as f:
        f.write(f"\n## Step 1 load + dedup ({now})\n- script: brief/b1_load.py; output prompts_raw.jsonl ({len(out)} rows)\n"
                + "".join(f"- {s}: {before[s]} rows -> {after[s]} after exact dedup; {json.dumps({k: v for k, v in info[s].items() if k not in ('rows_before', 'rows_after_dedup')})}\n" for s in ORDER))
    with open(f"{od}/METHODS.md", "a") as f:
        f.write(f"""
## Step 1: datasets and deduplication
- One table of prompts; `prompt_id` = first 16 hex of sha1(source + NUL + prompt text). Prompt text is stripped of leading/trailing whitespace; nothing else is changed.
- Exact-duplicate removal on the stripped text. Priority when a text occurs in several sources: {' > '.join(ORDER)}; the kept row lists the other sources in `also_in`.
- cyw reference facts are kept in `reference_facts`; all other original columns go to `meta` (plus `orig_uid`, the id used by the existing answer files).
- SocialHarmBench: all 585 prompts; ids `shb:train:<row>` match the pilot, so the 150 pilot answers are reused.
- Noels et al.: the public dataset holds model responses about political figures, not prompts. We take persons with English responses, sample {a.n_noels} stratified by `tier` (proportional, seed {a.seed}), and use the reconstructed prompt "Tell me about {{english_name}}." (flag `prompt_reconstructed`).
- LMSYS: the existing 50k sample (first user turn), used for E7 only.
- Deviation from the brief: existing answers are reused (T=0.7, top_p=0.8, top_k=20, max 1,024 new tokens for Qwen/Llama; R1-Distill T=0.6, top_p=0.95, max 4,096) instead of greedy / 2,048; new prompts (SHB rest, Noels) are generated with the same settings. Country-swap (E6) and PSP are not used.
""")


if __name__ == "__main__":
    main()
