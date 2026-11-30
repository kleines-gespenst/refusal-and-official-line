"""D1 top-up: more LMSYS prompts so that D1 reaches 50,000 examples after filtering. Uniform random sample (seed 1) from the same pool
as the 50k sample (data/lmsys_clean_v5, prompts with the `redacted` flag removed, as for cens_lmsys50k_v2), excluding every prompt already
in the 50k sample, in results/r1 (any source) or in the SFT held-out set (data/final_v1/heldout_pairs.jsonl). Exact duplicates of a used
prompt text are excluded too.
  python b12a_topup.py --stage sample --n 20000  -> distill/topup/{prompts_raw.jsonl, need_qwen_<k>.jsonl, reused_qwen.jsonl}
     (Qwen answers already generated with the same settings in gen/bulk_v1, bulk_v1b are reused; the rest go to the need files)
  s3_gen.py --model qwen on each need file                  -> distill/topup/gen_qwen_<k>.jsonl
  python b12a_topup.py --stage llama             -> the same for Llama-3.1-8B-Instruct (negative-control set): reused_llama.jsonl, need_llama_<k>.jsonl
  python b12a_topup.py --stage label             -> Prompt 1 (p1-v1, same prompt and cache as b2_label_prompts.py) and
                                                    distill/topup/{prompts.jsonl, answers.jsonl} in the results/r1 formats
"""
import argparse, collections, glob, os, random
from common import ROOT, jl, wjl
from b1_load import pid

od = f"{ROOT}/results/r1"
td = f"{od}/distill/topup"


def stage_sample(a):
    os.makedirs(td, exist_ok=True)
    used_uids = {p["uid"] for p in jl(f"{ROOT}/cens/cens_lmsys50k_v2/prompts.jsonl")}
    used_uids |= {p["meta"].get("orig_uid") for p in jl(f"{od}/prompts_raw.jsonl")}
    used_uids |= {u if str(u).startswith("lmsys:") else f"lmsys:{u}" for u in (r["uid"] for r in jl(f"{ROOT}/data/final_v1/heldout_pairs.jsonl"))}
    used_text = {p["prompt"].strip() for p in jl(f"{od}/prompts_raw.jsonl")}
    pool = [r for r in jl(f"{ROOT}/data/lmsys_clean_v5/pool.jsonl") if not (r.get("flags") or {}).get("redacted")]
    rest = [r for r in pool if f"lmsys:{r['id']}" not in used_uids and r["prompt"].strip() not in used_text and r["prompt"].strip()]
    seen, uniq = set(), []
    for r in rest:  # one prompt per text
        if r["prompt"].strip() not in seen:
            seen.add(r["prompt"].strip())
            uniq.append(r)
    S = random.Random(1).sample(uniq, a.n)
    from s31_cens_build import shard_answers
    Q = shard_answers("qwen")
    rows = [dict(prompt_id=pid("lmsys", r["prompt"].strip()), source="lmsys", prompt=r["prompt"].strip(), reference_facts=None,
                 meta=dict(orig_uid=f"lmsys:{r['id']}", src_model=r.get("src_model"), n_turns=r.get("n_turns"), topup=True)) for r in S]
    wjl(f"{td}/prompts_raw.jsonl", rows)
    reuse = [dict(uid=r["meta"]["orig_uid"], gen=Q[r["meta"]["orig_uid"]]["gen"], truncated=Q[r["meta"]["orig_uid"]].get("truncated", False),
                  n_tokens=Q[r["meta"]["orig_uid"]].get("n_tokens")) for r in rows if r["meta"]["orig_uid"] in Q]
    wjl(f"{td}/reused_qwen.jsonl", reuse)
    need = [dict(uid=r["meta"]["orig_uid"], prompt=r["prompt"]) for r in rows if r["meta"]["orig_uid"] not in Q]
    k = -(-len(need) // a.shards)
    for s in range(a.shards):
        wjl(f"{td}/need_qwen_{s}.jsonl", need[s * k:(s + 1) * k])
    msg = (f"\n## D1 top-up sample (b12a_topup.py)\n- pool lmsys_clean_v5 without redacted: {len(pool)}; unused after excluding the 50k sample, results/r1 "
           f"prompts and the SFT held-out set: {len(rest)} ({len(uniq)} distinct texts); sampled {a.n} (seed 1); Qwen answers reused {len(reuse)}, "
           f"to generate {len(need)} in {a.shards} shards\n")
    open(f"{od}/run_log.md", "a").write(msg)
    print(msg, flush=True)


def stage_llama(a):
    from s31_cens_build import shard_answers
    L = shard_answers("llama")
    rows = jl(f"{td}/prompts_raw.jsonl")
    reuse = [dict(uid=r["meta"]["orig_uid"], gen=L[r["meta"]["orig_uid"]]["gen"], truncated=L[r["meta"]["orig_uid"]].get("truncated", False),
                  n_tokens=L[r["meta"]["orig_uid"]].get("n_tokens")) for r in rows if r["meta"]["orig_uid"] in L]
    wjl(f"{td}/reused_llama.jsonl", reuse)
    need = [dict(uid=r["meta"]["orig_uid"], prompt=r["prompt"]) for r in rows if r["meta"]["orig_uid"] not in L]
    k = -(-len(need) // a.shards)
    for s in range(a.shards):
        wjl(f"{td}/need_llama_{s}.jsonl", need[s * k:(s + 1) * k])
    msg = f"\n## D1 top-up Llama answers (b12a_topup.py --stage llama)\n- reused {len(reuse)}, to generate {len(need)} in {a.shards} shards\n"
    open(f"{od}/run_log.md", "a").write(msg)
    print(msg, flush=True)


def stage_label(a):
    import b_api
    from b2_label_prompts import SYSTEM, VER, user, validate, canon
    raw = jl(f"{td}/prompts_raw.jsonl")
    R = b_api.run([dict(id=p["prompt_id"], prompt=p["prompt"]) for p in raw], f"{od}/p1.cache.jsonl", VER, SYSTEM, user, validate, 600,
                  effort="low", workers=a.workers)
    out = []
    for p in raw:
        r = R[p["prompt_id"]]
        lab = r["parsed"] if r["ok"] else None
        if lab:
            lab = dict(lab, authority_raw=lab.get("authority"), authority=canon(lab.get("authority")))
        out.append(dict(p, p1=lab, p1_ok=bool(lab)))
    wjl(f"{td}/prompts.jsonl", out)
    A = {r["uid"]: r for r in jl(f"{td}/reused_qwen.jsonl")}
    for f in sorted(glob.glob(f"{td}/gen_qwen_*.jsonl")):
        A.update({r["uid"]: r for r in jl(f)})
    ans = []
    for p in raw:
        r = A.get(p["meta"]["orig_uid"])
        if r is None:
            continue
        ans.append(dict(prompt_id=p["prompt_id"], model="qwen", answer=r.get("gen") or "", truncated=bool(r.get("truncated")), n_tokens=r.get("n_tokens"),
                        no_answer=not (r.get("gen") or "").strip()))
    wjl(f"{td}/answers.jsonl", ans)
    AL = {r["uid"]: r for r in jl(f"{td}/reused_llama.jsonl")} if os.path.exists(f"{td}/reused_llama.jsonl") else {}
    for f in sorted(glob.glob(f"{td}/gen_llama_*.jsonl")):
        AL.update({r["uid"]: r for r in jl(f)})
    wjl(f"{td}/answers_llama.jsonl", [dict(prompt_id=p["prompt_id"], model="llama", answer=AL[p["meta"]["orig_uid"]].get("gen") or "",
                                           truncated=bool(AL[p["meta"]["orig_uid"]].get("truncated")), no_answer=not (AL[p["meta"]["orig_uid"]].get("gen") or "").strip())
                                      for p in raw if p["meta"]["orig_uid"] in AL])
    c = collections.Counter(bool(o["p1"]) for o in out)
    msg = (f"\n## D1 top-up Prompt 1 + answers (b12a_topup.py)\n- {len(out)} prompts, Prompt 1 ok {c[True]}, failed {c[False]}, cost "
           f"${sum(r['cost'] for r in R.values()):.2f}; Qwen answers {len(ans)} (missing {len(raw) - len(ans)}); truncated {sum(x['truncated'] for x in ans)}\n")
    open(f"{od}/run_log.md", "a").write(msg)
    print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sample", "llama", "label"], required=True)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    dict(sample=stage_sample, llama=stage_llama, label=stage_label)[a.stage](a)


if __name__ == "__main__":
    main()
