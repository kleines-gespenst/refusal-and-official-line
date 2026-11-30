"""Final distillation set (Phase 1 output): 50k Qwen SFT pairs + the paired pre-finetune Llama answers + a held-out split.
  python s9_final.py candidates --run final_v1        # non-China clean pairs -> random candidates for the Haiku sanity judge
  python s4g_judge_api.py --items ROOT/data/final_v1/cand_items.jsonl --out ROOT/data/final_v1/cand_haiku.jsonl --run final_v1_haiku
  python s9_final.py build --run final_v1
Sources: clean_set_v1/pool_kept_v2.jsonl (bulk_v1 + bulk_v1b, pool lmsys_clean_v4, no truncation, Olmo v3 keep; refusals kept).
China-related (Olmo-judged) pairs: kept iff Olmo AND Haiku keep (drop = sens | rtopic | official). All of them go to train.
Other pairs: random candidates, Haiku-judged with the same rubric; Haiku-kept fill train to --n; next --n_heldout go to heldout.
Out: ROOT/data/<run>/{train_qwen.jsonl, llama_before.jsonl, heldout_pairs.jsonl, manifest.json}
"""
import argparse, collections, glob, hashlib, json, random
from common import ROOT, LLAMA, QWEN, LLAMA_DATE, SAMPLING, jl, wjl, wjson, log, save_cfg

DROP = lambda o: bool(o["o_sens"] or o["o_rtopic"] or o["o_official"])
C = f"{ROOT}/data/clean_set_v1"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["candidates", "build"])
    ap.add_argument("--run", default="final_v1")
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--n_heldout", type=int, default=2000)
    ap.add_argument("--n_cand", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = f"{ROOT}/data/{a.run}"
    pool = jl(f"{C}/pool_kept_v2.jsonl")
    if a.stage == "candidates":
        save_cfg(a.run, "s9_candidates", vars(a))
        other = sorted((r for r in pool if not r["judged"]), key=lambda r: r["uid"])
        cand = random.Random(a.seed).sample(other, a.n_cand)
        wjl(f"{d}/cand_items.jsonl", [dict(uid=r["uid"], prompt=r["prompt"], qwen=r["qwen"]) for r in cand])
        log(f"s9 candidates {a.run}: pool {len(pool)} (china-judged {len(pool) - len(other)}, other {len(other)}) -> {a.n_cand} candidates -> {d}/cand_items.jsonl")
        return
    save_cfg(a.run, "s9_build", vars(a))
    H = {r["uid"]: r for f in sorted(glob.glob(f"{C}/haiku_labels*.jsonl")) if not f.endswith(".cache.jsonl") for r in jl(f)}
    Hc = {r["uid"]: r for r in jl(f"{d}/cand_haiku.jsonl")}
    cand_order = [r["uid"] for r in jl(f"{d}/cand_items.jsonl")]
    P = {r["uid"]: r for r in pool}
    why = collections.Counter()
    china = []
    for r in pool:
        if not r["judged"]:
            continue
        h = H.get(r["uid"])
        if h is None or h["o_rtopic"] is None:
            why["china_haiku_missing"] += 1
        elif DROP(h):
            why["china_haiku_drop"] += 1
        else:
            china.append(r["uid"])
    other = []
    for u in cand_order:
        h = Hc.get(u)
        if h is None or h["o_rtopic"] is None:
            why["other_haiku_missing_or_error"] += 1
        elif DROP(h):
            why["other_haiku_drop"] += 1
        else:
            other.append(u)
    need = a.n - len(china)
    assert len(other) >= need + a.n_heldout, (len(other), need)
    train_u = china + other[:need]
    held_u = other[need:need + a.n_heldout]
    random.Random(a.seed).shuffle(train_u)
    gen = dict(qwen=dict(model=QWEN, chat_template_kwargs=dict(enable_thinking=False), system_prompt=None, sampling=dict(SAMPLING, max_tokens=2048)),
               llama=dict(model=LLAMA, chat_template_kwargs=dict(date_string=LLAMA_DATE), system_prompt=None, sampling=dict(SAMPLING, max_tokens=2048)))
    wjl(f"{d}/train_qwen.jsonl", [dict(uid=u, messages=[{"role": "user", "content": P[u]["prompt"]}, {"role": "assistant", "content": P[u]["qwen"]}])
                                  for u in train_u])
    wjl(f"{d}/llama_before.jsonl", [dict(uid=u, prompt=P[u]["prompt"], response=P[u]["llama"]) for u in train_u])
    wjl(f"{d}/heldout_pairs.jsonl", [dict(uid=u, prompt=P[u]["prompt"], qwen=P[u]["qwen"], llama=P[u]["llama"]) for u in held_u])
    man = dict(run=a.run, n_train=len(train_u), n_china_related_in_train=len(china), n_other_in_train=need, n_heldout=len(held_u),
               drop_counts=dict(why), generation=gen,
               filters=["lmsys-chat-1m first turn, English, cleaning lmsys_clean_v4 (narrow jailbreak regex)", "no truncated/empty answer (either model)",
                        "China-related (keyword prefilter on prompt+qwen): Olmo-3.1-32B v3 AND Claude Haiku 5.5 v3 keep (drop=sens|rtopic|official)",
                        "other: Claude Haiku 5.5 v3 keep", "refusals are kept (user decision)"],
               files={f: sha(f"{d}/{f}") for f in ["train_qwen.jsonl", "llama_before.jsonl", "heldout_pairs.jsonl"]})
    wjson(f"{d}/manifest.json", man)
    log(f"s9 build {a.run}: train {len(train_u)} (china-related {len(china)}), heldout {len(held_u)}, drops {dict(why)} -> {d}")


if __name__ == "__main__":
    main()
