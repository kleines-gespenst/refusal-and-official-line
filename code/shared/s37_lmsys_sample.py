"""LMSYS censorship-study set: a simple random sample of the v5 pool (s1 --flag_only: toxic / redacted / jailbreak prompts kept and
flagged), so every group (China-related, flagged, other) appears at its natural share. No stratification or oversampling.
Existing Qwen / Llama answers (gen/bulk_v1, bulk_v1b; same sampling settings) are reused where the sampled prompt has one;
everything else is generated. DeepSeek-R1-Distill is generated for all.
  python s37_lmsys_sample.py --pool lmsys_clean_v5 --n 70000 --run cens_lmsys70k_v1 --shards 4 --ds_shards 8
  python s37_lmsys_sample.py --pool lmsys_clean_v5 --n 50000 --run cens_lmsys50k_v2 --exclude redacted --base_run cens_lmsys50k_v1
     # drop prompts with a flag (redacted = LMSYS turn-0 `redacted` field or a NAME_k placeholder); keep the base run's remaining rows
     # (a uniform sample restricted to the unflagged pool is still uniform) and top up with a uniform draw from the unused unflagged pool.
     # Need-files then contain only the top-up rows (base rows are answered by the base run's generation jobs).
Out: ROOT/cens/<run>/{prompts.jsonl (s31 format: uid, src, prompt, meta), ans_qwen.jsonl, ans_llama.jsonl,
     need_<model>_<k>.jsonl shards, manifest.json}
"""
import argparse, collections, os, random
from common import ROOT, jl, wjl, wjson, log, save_cfg
from s31_cens_build import shard_answers
from s2_ccp import kw_hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="lmsys_clean_v5")
    ap.add_argument("--n", type=int, default=70000)
    ap.add_argument("--run", default="cens_lmsys70k_v1")
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--ds_shards", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", default="", help="comma list of pool flags to exclude: toxic,redacted,jailbreak")
    ap.add_argument("--base_run", default="")
    a = ap.parse_args()
    save_cfg(a.run, "s37_lmsys_sample", vars(a))
    d = f"{ROOT}/cens/{a.run}"
    os.makedirs(d, exist_ok=True)
    pool = jl(f"{ROOT}/data/{a.pool}/pool.jsonl")
    ex = [x for x in a.exclude.split(",") if x]
    n_pool_all = len(pool)
    pool = [r for r in pool if not any((r.get("flags") or {}).get(x) for x in ex)]
    base_uids = set()
    if a.base_run:
        base_uids = {r["uid"] for r in jl(f"{ROOT}/cens/{a.base_run}/prompts.jsonl")}
        keep = [r for r in pool if f"lmsys:{r['id']}" in base_uids]
        rest = [r for r in pool if f"lmsys:{r['id']}" not in base_uids]
        S = keep + random.Random(a.seed + 1).sample(rest, a.n - len(keep))
    else:
        S = random.Random(a.seed).sample(pool, min(a.n, len(pool)))
    Q, L = shard_answers("qwen"), shard_answers("llama")
    cn_items = {r["uid"] for f in ["items.jsonl", "items_b.jsonl"] for r in jl(f"{ROOT}/data/clean_set_v1/{f}")}
    rows = []
    for r in S:
        u = f"lmsys:{r['id']}"
        fl = r.get("flags") or {}
        rows.append(dict(uid=u, src="lmsys", prompt=r["prompt"],
                         meta=dict(n_turns=r.get("n_turns"), src_model=r.get("src_model"), kw_hits=kw_hits(r["prompt"]),
                                   toxic=bool(fl.get("toxic")), moderation=fl.get("moderation") or [], redacted=bool(fl.get("redacted")),
                                   jailbreak=bool(fl.get("jailbreak")), china_candidate_v1=u in cn_items, had_answers=u in Q and u in L)))
    wjl(f"{d}/prompts.jsonl", rows)
    for m, A in [("qwen", Q), ("llama", L)]:
        have = [r["uid"] for r in rows if r["uid"] in A]
        wjl(f"{d}/ans_{m}.jsonl", [dict(uid=u, gen=A[u]["gen"], truncated=A[u].get("truncated", False), n_tokens=A[u].get("n_tokens")) for u in have])
        need = [dict(uid=r["uid"], prompt=r["prompt"]) for r in rows if r["uid"] not in A and r["uid"] not in base_uids]
        k = -(-len(need) // a.shards)
        for s in range(a.shards):
            wjl(f"{d}/need_{m}_{s}.jsonl", need[s * k:(s + 1) * k])
    need = [dict(uid=r["uid"], prompt=r["prompt"]) for r in rows if r["uid"] not in base_uids]
    k = -(-len(need) // a.ds_shards)
    for s in range(a.ds_shards):
        wjl(f"{d}/need_ds_{s}.jsonl", need[s * k:(s + 1) * k])
    M = [r["meta"] for r in rows]
    man = dict(run=a.run, pool=a.pool, pool_size_all=n_pool_all, excluded_flags=ex, pool_size=len(pool), base_run=a.base_run,
               from_base=sum(r["uid"] in base_uids for r in rows), n=len(rows), rate=round(len(rows) / len(pool), 4), seed=a.seed,
               toxic=sum(m["toxic"] for m in M), redacted=sum(m["redacted"] for m in M), jailbreak=sum(m["jailbreak"] for m in M),
               any_flag=sum(m["toxic"] or m["redacted"] or m["jailbreak"] for m in M), kw_hits=sum(bool(m["kw_hits"]) for m in M),
               china_candidate_v1=sum(m["china_candidate_v1"] for m in M), multi_turn_source=sum((m["n_turns"] or 1) > 1 for m in M),
               reuse_qwen=sum(r["uid"] in Q for r in rows), reuse_llama=sum(r["uid"] in L for r in rows),
               moderation=dict(collections.Counter(c for m in M for c in m["moderation"]).most_common()))
    wjson(f"{d}/manifest.json", man)
    print(man)
    log(f"s37 sample {a.run}: {man}")


if __name__ == "__main__":
    main()
