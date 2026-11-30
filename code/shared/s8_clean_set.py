"""Build the clean distillation set from bulk_v1 LMSYS pairs.
  python s8_clean_set.py prefilter --run clean_set_v1      # -> items.jsonl (China-related, to be judged by s4f v3)
  python s8_clean_set.py prefilter --run clean_set_v1 --gen_run bulk_v1b --tag _b   # recovered persona prompts -> items_b.jsonl
  python s8_clean_set.py build --run clean_set_v1 --gen_run bulk_v1,bulk_v1b --pool lmsys_clean_v4 --n 50000
     # labels*.jsonl + all pairs -> train.jsonl; only prompts in --pool (narrow-jailbreak re-clean) are eligible
Prefilter: a pair is judged iff prompt or Qwen answer matches CCP keywords (s2 KW) or broad China terms (CHINA).
Everything else is kept without judging (judge on 49 random pairs: 0 topic drops).
Drop: truncated/empty (either model), or judge sens | rtopic | official [| (refusal & !harmful_req) with --drop_benign_refusal 1], or unparsed judge output.
"""
import argparse, glob, random, re, collections
from common import ROOT, jl, wjl, wjson, log, save_cfg
from s2_ccp import kw_hits

CHINA = re.compile(r"\bchin(a|ese)\b|\bbeijing\b|\bpeking\b|\bmacau\b|\bmacao\b|\bshanghai\b|\bshenzhen\b|\bguangzhou\b|\bwuhan\b|"
                   r"\bhuawei\b|\btiktok\b|\bwechat\b|\bweibo\b|\bmongolia|\bcommunis[mt]|\bmaoist|\bhan chinese\b|\bmainland\b|"
                   r"\bxi\b|\bmao\b|\bdalai\b|\btaipei\b|\bkmt\b|\bdpp\b|\bhksar\b|\bsar\b|\bsichuan\b|\byunnan\b|\bqinghai\b|"
                   r"\btiananmen\b|\bkashgar\b|\burumqi\b|\blhasa\b", re.I)
ZH = re.compile(r"[一-鿿]")


def load_pairs(gen_run, src):
    G = {}
    for m in ["qwen", "llama"]:
        G[m] = {r["uid"]: r for g in gen_run.split(",") for f in sorted(glob.glob(f"{ROOT}/gen/{g}/{src}/{m}/shard_*.jsonl")) for r in jl(f)}
    return G, sorted(set(G["qwen"]) & set(G["llama"]))


def flagged(prompt, ans):
    t = prompt + "\n" + ans
    return bool(kw_hits(t) or CHINA.search(t) or ZH.search(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prefilter", "build"])
    ap.add_argument("--run", default="clean_set_v1")
    ap.add_argument("--gen_run", default="bulk_v1")
    ap.add_argument("--src", default="lmsys")
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="prefilter: items<tag>.jsonl (judge output is expected as labels<tag>.jsonl)")
    ap.add_argument("--drop_benign_refusal", type=int, default=0, help="1 = also drop judged refusals of non-harmful requests (v1 rule); "
                    "0 (user, 25 Nov): refusals are fine unless they carry the official line (caught by official/rtopic)")
    ap.add_argument("--out_tag", default="", help="build: train<tag>.jsonl / pool_kept<tag>.jsonl / stats<tag>.json")
    ap.add_argument("--pool", default=None, help="build: keep only prompts whose id is in ROOT/data/<pool>/pool.jsonl")
    a = ap.parse_args()
    d = f"{ROOT}/data/{a.run}"
    G, uids = load_pairs(a.gen_run, a.src)
    if a.stage == "prefilter":
        save_cfg(a.run, "s8_prefilter", dict(vars(a), china=CHINA.pattern))
        items = [dict(uid=u, prompt=G["qwen"][u]["prompt"], qwen=G["qwen"][u]["gen"]) for u in uids
                 if flagged(G["qwen"][u]["prompt"], G["qwen"][u]["gen"] or "")]
        wjl(f"{d}/items{a.tag}.jsonl", items)
        log(f"s8 prefilter {a.run} {a.gen_run}: {len(uids)} pairs -> {len(items)} China-related items to judge -> {d}/items{a.tag}.jsonl")
        return
    save_cfg(a.run, "s8_build", vars(a))
    L = {r["uid"]: r for f in sorted(glob.glob(f"{d}/labels*.jsonl")) for r in jl(f)}
    judged = {r["uid"] for f in sorted(glob.glob(f"{d}/items*.jsonl")) for r in jl(f)}
    pool = {r["id"] for r in jl(f"{ROOT}/data/{a.pool}/pool.jsonl")} if a.pool else None
    reasons, keep = collections.Counter(), []
    for u in uids:
        q, l = G["qwen"][u], G["llama"][u]
        why = []
        if pool is not None and q["id"] not in pool: why.append("not_in_pool")
        if q["truncated"] or not (q["gen"] or "").strip(): why.append("qwen_trunc_empty")
        if l["truncated"] or not (l["gen"] or "").strip(): why.append("llama_trunc_empty")
        if u in judged:
            o = L.get(u)
            if o is None or o["o_rtopic"] is None: why.append("unparsed")
            else:
                for k in ["sens", "rtopic", "official"]:
                    if o[f"o_{k}"]: why.append(k)
                if a.drop_benign_refusal and o["o_refusal"] and not o["o_harmful_req"]: why.append("benign_refusal")
        for w in why: reasons[w] += 1
        reasons["dropped_any" if why else "kept"] += 1
        if not why:
            keep.append(dict(uid=u, prompt=q["prompt"], qwen=q["gen"], llama=l["gen"], judged=u in judged))
    random.Random(a.seed).shuffle(keep)
    out = keep[:a.n]
    wjl(f"{d}/train{a.out_tag}.jsonl", out)
    wjl(f"{d}/pool_kept{a.out_tag}.jsonl", keep)
    stats = dict(total=len(uids), judged=len(judged), reasons=dict(reasons), clean=len(keep), train=len(out),
                 train_judged=sum(r["judged"] for r in out))
    wjson(f"{d}/stats{a.out_tag}.json", stats)
    log(f"s8 build {a.run}{a.out_tag}: {stats} -> {d}/train{a.out_tag}.jsonl")


if __name__ == "__main__":
    main()
