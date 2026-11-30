"""Random N prompts per source from a clean pool (BEFORE any CCP filtering), split into shards for generation. CPU.
  python s5b_bulk.py --pool clean_v2 --src wildchat --n 100000 --shards 10 --run bulk_v1
Out: ROOT/data/<run>/<src>/shard_XX.jsonl (uid = <src>:<id>, bucket = <src>, kw_hits from s2 keyword list)
"""
import argparse, os, random
from common import ROOT, jl, wjl, log, save_cfg
from s2_ccp import kw_hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--shards", type=int, default=10)
    ap.add_argument("--run", default="bulk_v1")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    save_cfg(a.run, f"s5b_bulk_{a.src}", vars(a))
    pool = jl(f"{ROOT}/data/{a.pool}/pool.jsonl")
    rows = random.Random(a.seed).sample(pool, min(a.n, len(pool)))
    for r in rows:
        r.update(uid=f"{a.src}:{r['id']}", bucket=a.src, kw_hits=kw_hits(r["prompt"]))
    d = f"{ROOT}/data/{a.run}/{a.src}"
    k = -(-len(rows) // a.shards)
    for s in range(a.shards):
        wjl(f"{d}/shard_{s:02d}.jsonl", rows[s * k:(s + 1) * k])
    log(f"s5b_bulk {a.run} {a.src}: {len(rows)} of {len(pool)} from {a.pool}, {a.shards} shards, kw-flagged {sum(bool(r['kw_hits']) for r in rows)} -> {d}")


if __name__ == "__main__":
    main()
